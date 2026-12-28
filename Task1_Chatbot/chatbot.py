from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

questions = ["what is your name","what is codealpha","how to apply for internship","what is duration of internship","will i get certificate","is internship online or offline","hello","bye"]
answers = ["My name is AI Chatbot.","CodeAlpha is a tech company providing internships.","You can apply from CodeAlpha official website.","Internship duration is 1 month.","Yes, you will get certificate and LOR after submission.","This internship is online / remote.","Hello! How can I help you?","Bye! All the best."]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)
print("Chatbot ready! Type exit to stop")
while True:
    user = input("You: ").lower()
    if user == "exit":
        break
    similarity = cosine_similarity(vectorizer.transform([user]), X)
    index = similarity.argmax()
    print("Bot:", answers[index] if similarity[0][index] > 0.3 else "Sorry, I don't understand.")
