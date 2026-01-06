import argparse
import sys
import config
from trainer import Trainer
from predictor import PricePredictor


def train_model(args):
    print("\ntraining mode")
    
    trainer = Trainer()
    days = args.days if args.days else config.HISTORICAL_DAYS
    epochs = args.epochs if args.epochs else config.EPOCHS
    
    print(f"configuration: {days} days, {epochs} epochs, batch size {config.BATCH_SIZE}")
    
    history = trainer.train_initial_model(days=days, epochs=epochs)
    
    print(f"\nfinal metrics:")
    print(f"loss: {history['final_metrics']['loss']:.6f}")
    print(f"mae: {history['final_metrics']['mae']:.6f}")
    print(f"mape: {history['final_metrics']['mape']:.2f}%")


def predict_continuous(args):
    print("\nprediction mode (continuous)")
    predictor = PricePredictor()
    predictor.run_continuous()


def predict_once(args):
    print("\nprediction mode (single)")
    
    predictor = PricePredictor()
    result = predictor.predict_next_price()
    
    print(f"\ntimestamp: {result['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"current price: ${result['current_price']:,.2f}")
    print(f"predicted price: ${result['predicted_price']:,.2f}")
    print(f"expected change: ${result['price_change']:+,.2f} ({result['price_change_percent']:+.2f}%)")


def main():
    parser = argparse.ArgumentParser(description='crypto price prediction system')
    
    subparsers = parser.add_subparsers(dest='command', help='command to execute')
    
    train_parser = subparsers.add_parser('train', help='train the initial model')
    train_parser.add_argument('--days', type=int, help=f'days of historical data (default: {config.HISTORICAL_DAYS})')
    train_parser.add_argument('--epochs', type=int, help=f'number of epochs (default: {config.EPOCHS})')
    
    predict_parser = subparsers.add_parser('predict', help='make predictions')
    predict_parser.add_argument('--once', action='store_true', help='make single prediction instead of continuous')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    try:
        if args.command == 'train':
            train_model(args)
        elif args.command == 'predict':
            if args.once:
                predict_once(args)
            else:
                predict_continuous(args)
    except KeyboardInterrupt:
        print("\n\noperation cancelled")
        sys.exit(0)
    except Exception as e:
        print(f"\nerror: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()