from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load CSV
data = pd.read_csv("portfolio_chatbot_data.csv")

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    chat = ""
    msg = ""

    if request.method == "POST":
        old_chat = request.form.get("chat", "")
        user_question = request.form.get("qts", "")

        if user_question.strip() != "":
            user_question = user_question.lower().strip()

            # Combine user question with dataset questions
            questions = data["question"].str.lower().tolist()
            texts = [user_question] + questions

            # Vectorize text
            cv = CountVectorizer()
            vectors = cv.fit_transform(texts)

            # Compute similarity
            similarity = cosine_similarity(vectors)

            scores = similarity[0][1:]
            data["score"] = scores

            # Get best match
            best_match = data.sort_values(by="score", ascending=False)

            if best_match.iloc[0]["score"] < 0.2:
                msg = "Chitty 🤖: Sorry, I don't understand. Please contact me at 9892917444."
            else:
                answer = best_match.iloc[0]["answer"]
                msg = "Chitty 🤖: " + answer

            # Update chat
            new_chat = f"You: {user_question}\n{msg}\n"
            chat = old_chat + new_chat

    return render_template("home.html", chat=chat, msg=msg)


#app.run(debug=True, use_reloader=True)