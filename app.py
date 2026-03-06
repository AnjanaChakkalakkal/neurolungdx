import os
import inspect
import numpy as np
import cv2
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.utils import secure_filename
from PIL import Image
import openai


# ─── OpenRouter Chatbot Setup ─────────────────────────────────────────────────
openai.api_base = "https://openrouter.ai/api/v1"
openai.api_key  = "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"


app = Flask(__name__)
app.secret_key = '8f3a1b4c9e2d7a0f5c6b1d8e3f4a2c9'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}


# ─── Load Models ──────────────────────────────────────────────────────────────
chest_model = tf.keras.models.load_model('models/pneumonia_cnn_model.h5')

def build_brain_model():
    base_model = tf.keras.applications.Xception(
        include_top=False,
        weights=None,
        input_shape=(299, 299, 3),
        pooling='max'
    )
    inputs  = tf.keras.Input(shape=(299, 299, 3))
    x       = base_model(inputs, training=False)
    x       = tf.keras.layers.Flatten()(x)
    x       = tf.keras.layers.Dropout(0.3)(x)
    x       = tf.keras.layers.Dense(128, activation='relu')(x)
    x       = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(4, activation='softmax')(x)
    model   = tf.keras.Model(inputs, outputs)
    return model

brain_model = build_brain_model()
brain_model.load_weights('models/brain_tumor_xception.h5')
print("✅ Brain model loaded successfully")


# ─── Layer Names ──────────────────────────────────────────────────────────────
CHEST_LAST_CONV = 'conv2d_5'
BRAIN_LAST_CONV = 'block14_sepconv2_act'
BRAIN_CLASSES   = ['glioma', 'meningioma', 'notumor', 'pituitary']


# ─── UTILITY FUNCTIONS ────────────────────────────────────────────────────────
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_chest(filepath):
    img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (150, 150))
    img = img / 255.0
    img = img.reshape(1, 150, 150, 1)
    return img.astype(np.float32)

def preprocess_brain(filepath):
    img = Image.open(filepath).convert('RGB')
    img = img.resize((299, 299))
    img = np.array(img, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def _call_layer(layer, x, training):
    try:
        if 'training' in inspect.signature(layer.call).parameters:
            return layer(x, training=training)
        else:
            return layer(x)
    except TypeError:
        try:
            return layer(x, training=training)
        except Exception:
            return layer(x)


# ─── GRAD-CAM FUNCTIONS ───────────────────────────────────────────────────────
def make_chest_gradcam(img_array):
    img_tensor = tf.cast(img_array, tf.float32)

    with tf.GradientTape(persistent=True) as tape:
        tape.watch(img_tensor)
        x = img_tensor
        conv_output = None
        for layer in chest_model.layers:
            x = _call_layer(layer, x, training=True)
            if layer.name == CHEST_LAST_CONV:
                conv_output = x
                tape.watch(conv_output)
        loss = x[:, 0]

    grads = tape.gradient(loss, conv_output)
    del tape

    print(f"  [Chest] grads None:{grads is None}")
    if grads is not None:
        print(f"  [Chest] min:{tf.reduce_min(grads).numpy():.6f} "
              f"max:{tf.reduce_max(grads).numpy():.6f}")

    if grads is None or tf.reduce_max(tf.abs(grads)).numpy() == 0:
        print("⚠️  Chest: zero gradients — mean activation fallback")
        heatmap = tf.reduce_mean(conv_output[0], axis=-1).numpy()
    else:
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2)).numpy()
        conv_out = conv_output[0].numpy()
        for i in range(pooled_grads.shape[-1]):
            conv_out[:, :, i] *= pooled_grads[i]
        heatmap = np.mean(conv_out, axis=-1)

    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()

    print(f"✅ Chest heatmap min:{heatmap.min():.3f} max:{heatmap.max():.3f}")
    return heatmap

def make_brain_gradcam(img_array, pred_index):
    img_tensor = tf.cast(img_array, tf.float32)
    xception   = brain_model.layers[1]

    target_layer = None
    for layer in xception.layers:
        if layer.name == BRAIN_LAST_CONV:
            target_layer = layer
            break

    if target_layer is None:
        raise ValueError(f"Layer '{BRAIN_LAST_CONV}' not found in Xception.")

    mini_model = tf.keras.models.Model(
        inputs=xception.input,
        outputs=[target_layer.output, xception.output]
    )

    with tf.GradientTape() as tape:
        tape.watch(img_tensor)
        conv_output, xception_out = mini_model(img_tensor, training=False)
        tape.watch(conv_output)

        out = xception_out
        for layer in brain_model.layers[2:]:
            out = _call_layer(layer, out, training=False)

        loss = out[:, pred_index]

    grads = tape.gradient(loss, conv_output)

    print(f"  [Brain] grads None:{grads is None}")
    if grads is not None:
        print(f"  [Brain] min:{tf.reduce_min(grads).numpy():.6f} "
              f"max:{tf.reduce_max(grads).numpy():.6f}")

    if grads is None or tf.reduce_max(tf.abs(grads)).numpy() == 0:
        print("⚠️  Brain: zero gradients — mean activation fallback")
        heatmap = tf.reduce_mean(conv_output[0], axis=-1).numpy()
    else:
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2)).numpy()
        conv_out = conv_output[0].numpy()
        for i in range(pooled_grads.shape[-1]):
            conv_out[:, :, i] *= pooled_grads[i]
        heatmap = np.mean(conv_out, axis=-1)

    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()

    print(f"✅ Brain heatmap min:{heatmap.min():.3f} max:{heatmap.max():.3f}")
    return heatmap

def save_gradcam_overlay(original_filepath, heatmap, output_filepath, is_grayscale=False):
    if is_grayscale:
        original = cv2.imread(original_filepath, cv2.IMREAD_GRAYSCALE)
        if original is None:
            raise FileNotFoundError(f"Cannot read: {original_filepath}")
        h, w = original.shape
        original_bgr = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    else:
        original_bgr = cv2.imread(original_filepath, cv2.IMREAD_COLOR)
        if original_bgr is None:
            raise FileNotFoundError(f"Cannot read: {original_filepath}")
        h, w = original_bgr.shape[:2]

    heatmap_uint8   = np.uint8(255 * cv2.resize(heatmap, (w, h)))
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    superimposed    = cv2.addWeighted(original_bgr, 0.6, heatmap_colored, 0.4, 0)
    cv2.imwrite(output_filepath, superimposed)
    print(f"✅ Overlay saved → {output_filepath}")


# ─── ROUTES (LOGICAL ORDER) ───────────────────────────────────────────────────
# Change your existing login route to this:
@app.route('/')
def index():
    return render_template('login.html')   # landing page

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        if username and password:
            session['user'] = username
            return redirect(url_for('dashboard'))
        flash('Invalid credentials.')
    return render_template('login_form.html')  # actual form

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))





@app.route('/register')
def register():
    return render_template('register.html')

@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html', user=session['user'])

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        scan_type = request.form.get('scan_type')
        file      = request.files.get('file')

        if not file or not allowed_file(file.filename):
            flash('Please upload a valid image (PNG/JPG/JPEG).')
            return redirect(request.url)

        filename     = secure_filename(file.filename)
        filepath     = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        cam_filename = "cam_" + filename
        cam_filepath = os.path.join(app.config['UPLOAD_FOLDER'], cam_filename)

        try:
            if scan_type == 'chest':
                processed_img = preprocess_chest(filepath)
                prob          = float(chest_model.predict(processed_img)[0][0])
                print(f"  Chest raw prob: {prob:.4f}")

                if prob >= 0.5:
                    label      = 'NORMAL'
                    confidence = round(prob * 100, 2)
                else:
                    label      = 'PNEUMONIA'
                    confidence = round((1 - prob) * 100, 2)

                try:
                    heatmap = make_chest_gradcam(processed_img)
                    save_gradcam_overlay(filepath, heatmap, cam_filepath, is_grayscale=True)
                except Exception as e:
                    import traceback
                    print(f"❌ Chest Grad-CAM Error: {e}")
                    traceback.print_exc()
                    cam_filename = filename

            else:
                processed_img = preprocess_brain(filepath)
                preds         = brain_model.predict(processed_img)
                class_index   = int(np.argmax(preds[0]))
                label         = BRAIN_CLASSES[class_index].upper()
                confidence    = round(float(preds[0][class_index]) * 100, 2)
                print(f"  Brain preds: {preds[0]}, class: {class_index}")

                try:
                    heatmap = make_brain_gradcam(processed_img, class_index)
                    save_gradcam_overlay(filepath, heatmap, cam_filepath, is_grayscale=False)
                except Exception as e:
                    import traceback
                    print(f"❌ Brain Grad-CAM Error: {e}")
                    traceback.print_exc()
                    cam_filename = filename

        except Exception as e:
            import traceback
            print(f"❌ Prediction Error: {e}")
            traceback.print_exc()
            flash(f'Prediction failed: {str(e)}')
            return redirect(request.url)

        return render_template(
            'result.html',
            prediction=label,
            confidence=confidence,
            original_img=filename,
            heatmap_img=cam_filename,
            scan_type=scan_type
        )

    return render_template('predict.html')

@app.route('/chat', methods=['POST'])
def chat():
    data       = request.get_json()
    user_msg   = data.get('message', '')
    prediction = data.get('prediction', '')
    scan_type  = data.get('scan_type', '')

    system_prompt = f"""You are a helpful medical AI assistant inside a diagnostic
tool called MedScan AI. The AI just analyzed a {scan_type} scan and detected: {prediction}.

Your role:
- Answer questions about this diagnosis clearly and simply
- Explain what the condition means, symptoms, causes, and treatment options
- Always remind the user to consult a real doctor for clinical confirmation
- Keep responses concise (3-5 sentences max)
- Do NOT make definitive medical claims."""

    try:
        completion = openai.ChatCompletion.create(
            model="meta-llama/llama-3.1-70b-instruct",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_msg}
            ],
            max_tokens=300,
            temperature=0.4,
        )
        reply = completion.choices[0].message["content"]
    except Exception as e:
        print(f"❌ OpenRouter Error: {e}")
        reply = "Sorry, I could not process that. Please consult a doctor directly."

    return jsonify({'reply': reply})

@app.route('/debug_layers')
def debug_layers():
    output = "<h3>brain_model.layers</h3><pre>"
    for i, layer in enumerate(brain_model.layers):
        output += f"[{i}] {layer.name}  ({layer.__class__.__name__})\n"
    output += "</pre><h3>Xception last 8 layers</h3><pre>"
    xception = brain_model.layers[1]
    for layer in xception.layers[-8:]:
        try:
            shape = layer.output.shape
        except Exception:
            shape = "N/A"
        output += f"{layer.name}  →  {shape}\n"
    return output


if __name__ == '__main__':
    app.run(debug=True, port=5000)
