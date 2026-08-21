import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_squared_error
import tqdm


class data_process:
    def __init__(self):
        pass

    def scale_to_01(self, x):
        return (x + 1) / 2

    def data_loading(self, questions, answers1, answers2, score):
        questions = np.loadtxt(questions)
        answers1 = np.loadtxt(answers1)
        answers2 = np.loadtxt(answers2)
        score = np.loadtxt(score)
        score = self.scale_to_01(score)
        score[score > 0.5] = 1
        score[score < 0.5] = 0
        return questions, answers1, answers2, score

    def data_double(self, questions, answers1, answers2, score):
        questions_double = np.r_[questions, questions]
        answers1_double = np.r_[answers1, answers2]
        answers2_double = np.r_[answers2, answers1]
        score_double = np.r_[score, np.array([1 - i for i in score])]
        return questions_double, answers1_double, answers2_double, score_double

    def data_combine(self, questions, y1, y2):
        return np.c_[questions, y1, y2]

    def test_accuracy(self, y_test, y_predict):
        right_or_wrong = 0
        no_use_question = 0
        for i in range(len(y_test)):
            if (y_test[i] > 0.5 and y_predict[i] > 0.5) or (y_test[i] < 0.5 and y_predict[i] < 0.5):
                right_or_wrong += 1
            elif y_test[i] == 0.5:
                no_use_question += 1
        accuracy = right_or_wrong / (len(y_test) - no_use_question) * 100
        return accuracy


def main():
    parser = argparse.ArgumentParser(description="Supervised learning baselines for human preference")
    parser.add_argument("--model", choices=["linear", "sgd"], default="linear")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--sgd-iter", type=int, default=1500)
    parser.add_argument("--sgd-lr", type=float, default=0.01)
    args = parser.parse_args()

    DP = data_process()
    questions, y1, y2, score = DP.data_loading(
        "../data/x_new3.csv", "../data/y1_new3.csv", "../data/y2_new3.csv", "../data/score_new3.csv"
    )
    questions, y1, y2, score = DP.data_double(questions, y1, y2, score)
    X = DP.data_combine(questions, y1, y2)
    X_train, X_test, y_train, y_test = train_test_split(X, score, random_state=args.random_state, test_size=args.test_size)

    if args.model == "linear":
        model = LinearRegression()
        model.fit(X_train, y_train)
    else:
        model = SGDRegressor(max_iter=1, tol=None, random_state=args.random_state, learning_rate="constant", eta0=args.sgd_lr)
        losses = []
        for _ in tqdm.tqdm(range(args.sgd_iter)):
            model.partial_fit(X_train, y_train)
            predictions = model.predict(X_train)
            losses.append(mean_squared_error(y_train, predictions))
        plt.plot(losses)
        plt.title("Loss per Iteration")
        plt.xlabel("Iteration")
        plt.ylabel("Squared Loss")
        plt.grid(True)
        plt.savefig("../results/plots/v7/SGD")

    accuracy_train = DP.test_accuracy(y_train, model.predict(X_train))
    accuracy_test = DP.test_accuracy(y_test, model.predict(X_test))
    print(f"====> Training set Accuracy%: {accuracy_train:.2f} %")
    print(f"====> Testing set Accuracy%: {accuracy_test:.2f} %")


if __name__ == "__main__":
    main()
