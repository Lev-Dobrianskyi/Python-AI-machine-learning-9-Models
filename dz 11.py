import nltk
from gensim.models import Word2Vec
from nltk.corpus import stopwords
import speech_recognition as sr

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))


def clear_text(text):
    text = text.lower()
    words = text.split()
    filtered_words = []
    for word in words:
        if word not in stop_words:
            filtered_words.append(word)
    return filtered_words


corpus = [
    "Transistors are tiny switches that form the building blocks of modern processors.",
    "Wi-Fi lets devices connect to networks without physical cables.",
    "Databases store and organize information for efficient retrieval.",
    "Cybersecurity protects systems and data from digital attacks.",
    "APIs allow different software applications to communicate with each other.",
    "Cloud storage keeps files on remote servers instead of local drives.",
    "Operating systems manage hardware and software resources on a computer.",
    "Encryption converts readable data into a coded format for security.",
    "Smartphones combine computing, communication, and sensing in one device.",
    "The internet routes data packets between computers around the world.",
    "Graphics processing units accelerate many types of parallel computations.",
    "Open-source software allows anyone to inspect and modify its source code.",
    "Version control systems track changes to code over time.",
    "Containers package applications with their dependencies for consistent deployment.",
    "Microservices split applications into small independent services.",
    "Firewalls filter network traffic to block unauthorized access.",
    "Phishing attacks trick users into revealing sensitive information.",
    "Backups help recover data after hardware failures or accidents.",
    "Authentication verifies the identity of users and systems.",
    "Virtualization lets multiple operating systems run on one physical machine.",
    "Data centers house servers that power many online services.",
    "Bluetooth enables short-range wireless communication between devices.",
    "GPS uses satellites to determine location on Earth.",
    "5G networks provide faster wireless connections with lower latency.",
    "Internet of Things devices connect everyday objects to digital networks.",
    "Compilers translate source code into machine-readable instructions.",
    "Debugging is the process of finding and fixing software defects.",
    "Software testing checks whether programs behave as intended.",
    "Routers direct network traffic between different devices and networks.",
    "Solid-state drives store data electronically without moving parts.",
]

filtered_corpus = [clear_text(sentence) for sentence in corpus]

model = Word2Vec(filtered_corpus, vector_size=100, window=5, min_count=1, workers=4, epochs=100)

while True:
    text = input("Input text (or type 'exit' to quit): ")

    if text.lower() == 'exit':
        break

    user_words = clear_text(text)
    known_words = [word for word in user_words if word in model.wv]

    if not known_words:
        print("Sorry, none of those words are in the vocabulary.")
        continue

    similar = model.wv.most_similar(positive=known_words, topn=5)

    print("Most similar words:")
    for word, score in similar:
        print(f"  {word}: {score:.4f}")

    print(f"Total words in model's vocabulary: {len(model.wv)}")
    print(f"All words in model's vocabulary: {list(model.wv.index_to_key)}")
    print(f"Vectors for 5 user-entered, known words:")
    for word in known_words[:5]:
        print(f"Vector for '{word}': {model.wv[word]}")