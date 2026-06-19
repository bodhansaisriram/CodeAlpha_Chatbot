from flask import Flask, render_template, request, jsonify
from chatbot import FAQChatbot

app = Flask(__name__)

# Load the chatbot once when the server starts (not on every request)
bot = FAQChatbot("faqs.csv")


@app.route("/")
def home():
    # Renders the chat UI page
    return render_template("index.html")


@app.route("/get_response", methods=["POST"])
def get_response():
    # Get the message sent from the webpage's JavaScript
    user_message = request.json.get("message", "")

    answer, score = bot.get_response(user_message)

    # Send back the answer as JSON, which the JS code will display
    return jsonify({"answer": answer, "confidence": round(float(score), 2)})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
