from backtest import Backtest


def main():
    bt = Backtest("config.json")
    bt.run()


if __name__ == "__main__":
    main()
