import argparse

from sms_spam.models.predict import predict
from sms_spam.pipelines.training_pipeline import train_classic


def main():
    parser = argparse.ArgumentParser(prog="sms_spam", description="SMS spam detection")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("train", help="Train the classic model from scratch and save it")

    predict_cmd = commands.add_parser("predict", help="Classify one or more messages")
    predict_cmd.add_argument("--text", nargs="+", required=True, help="Message(s) to classify")

    args = parser.parse_args()

    if args.command == "train":
        print(train_classic())
    elif args.command == "predict":
        for result in predict(args.text):
            print(f"{result['label']:4}  {result['score']:+.3f}  {result['message']}")


if __name__ == "__main__":
    main()