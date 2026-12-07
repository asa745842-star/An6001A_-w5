import gradio as gr, joblib, os
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
def predict(headline):
  model = joblib.load("model.pkl")
  vectorizer = joblib.load("vectorizer.pkl")
  return model.predict(vectorizer.transform([headline]))[0]

port = int(os.environ.get("PORT", 7860))
iface = gr.Interface(fn=predict, inputs="text", outputs="text")
iface.launch(server_name="0.0.0.0", server_port=port)


