import joblib

pipeline = joblib.load(
    "model/artifacts/best_pipeline.pkl"
)


def predict_message(message):

    prediction = pipeline.predict(
        [message]
    )[0]

    probabilities = pipeline.predict_proba(
        [message]
    )[0]

    spam_probability = probabilities[1]

    return {
        "prediction":
            "SPAM" if prediction == 1 else "HAM",

        "spam_probability":
            round(spam_probability * 100, 2)
    }


if __name__ == "__main__":

    text = input(
        "Enter message: "
    )

    result = predict_message(
        text
    )

    print("\nResult")
    print("-" * 20)

    print(
        f"Prediction: {result['prediction']}"
    )

    print(
        f"Spam Probability: {result['spam_probability']}%"
    )