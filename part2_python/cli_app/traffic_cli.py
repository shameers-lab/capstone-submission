import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class LoggingArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        for original, safe in zip(sys.argv[1:], sanitized_arguments(sys.argv[1:])):
            if original != safe:
                message = message.replace(original, safe)
        logger.error('Invalid CLI arguments: %s', message)
        self.exit(2)


def configure_logger() -> None:
    logger_obj = logging.getLogger()
    logger_obj.setLevel(logging.DEBUG)
    for handler in logger_obj.handlers[:]:
        logger_obj.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(name)s | %(message)s')

    log_path = Path(__file__).resolve().parents[1] / 'pipeline.log'
    file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    stream.setLevel(logging.INFO)
    logger_obj.addHandler(file_handler)
    logger_obj.addHandler(stream)


def load_data(data_path: Path, required_columns: set[str] | None = None) -> pd.DataFrame:
    if not data_path.exists():
        raise FileNotFoundError(f'Input dataset not found: {data_path.name}')
    if not data_path.is_file():
        raise ValueError(f'Input dataset is not a file: {data_path.name}')
    try:
        df = pd.read_csv(
            data_path,
            keep_default_na=False,
            na_values=['', 'NaN', 'nan', 'NA', 'N/A', 'NULL'],
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f'Input dataset is empty: {data_path.name}') from exc
    except (pd.errors.ParserError, UnicodeError) as exc:
        raise ValueError(f'Input dataset could not be parsed: {data_path.name}') from exc
    except OSError as exc:
        raise ValueError(f'Input dataset could not be read: {data_path.name} ({exc.strerror or type(exc).__name__})') from exc

    required = {'date_time'} | (required_columns or set())
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Input dataset is missing required columns: {", ".join(sorted(missing))}')
    if df.empty:
        raise ValueError(f'Input dataset has no records: {data_path.name}')
    df['date_time'] = pd.to_datetime(df['date_time'], errors='coerce')
    if df['date_time'].isna().any():
        raise ValueError(f'Input dataset contains invalid timestamps: {data_path.name}')
    if 'traffic_volume' in required:
        df['traffic_volume'] = pd.to_numeric(df['traffic_volume'], errors='raise')
        if df['traffic_volume'].isna().any():
            raise ValueError(f'Input dataset contains missing traffic volumes: {data_path.name}')
    if 'weather_main' in required:
        df['weather_main'] = df['weather_main'].astype('string')
    return df


def parse_timestamp(value: str) -> pd.Timestamp:
    try:
        return pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid timestamp: {value}. Use YYYY-MM-DD HH:MM:SS format.') from exc


def query_timestamp(df: pd.DataFrame, timestamp: str) -> pd.DataFrame:
    ts = parse_timestamp(timestamp)
    match = df[df['date_time'] == ts]
    if match.empty:
        raise ValueError(f'No records found for timestamp {timestamp}.')
    return match


def query_high_traffic(df: pd.DataFrame, threshold: int) -> pd.DataFrame:
    if threshold <= 0:
        raise ValueError('Threshold must be positive.')
    return df[df['traffic_volume'] > threshold].sort_values('traffic_volume', ascending=False)


def query_day_type(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    weekday = df[df['date_time'].dt.day_of_week < 5]
    weekend = df[df['date_time'].dt.day_of_week >= 5]
    return pd.DataFrame({
        'day_type': ['Weekday', 'Weekend'],
        'avg_traffic': [weekday['traffic_volume'].mean(), weekend['traffic_volume'].mean()],
    })


def query_weather(df: pd.DataFrame, weather: str) -> pd.DataFrame:
    matches = df[df['weather_main'].fillna('Unknown').str.lower() == weather.lower().strip()]
    if matches.empty:
        raise ValueError(f'No rows found for weather condition: {weather}')
    return matches


def sanitized_arguments(arguments: list[str]) -> list[str]:
    logged = arguments.copy()
    for index, value in enumerate(logged):
        option, separator, argument = value.partition('=')
        if len(option) > 2 and '--data'.startswith(option):
            if separator:
                logged[index] = f'{option}={Path(argument).name}'
            elif index + 1 < len(logged):
                logged[index + 1] = Path(logged[index + 1]).name
    return logged


def main() -> None:
    configure_logger()
    logger.info('CLI request invoked with arguments: %s', sanitized_arguments(sys.argv[1:]))
    root = Path(__file__).resolve().parents[2]
    parser = LoggingArgumentParser(description='Traffic analysis CLI for smart city capstone')
    parser.add_argument(
        '--data',
        default=str(root / 'part2_python' / 'data' / 'processed' / 'traffic_cleaned.csv'),
        help='Path to the processed traffic CSV file',
    )
    subparsers = parser.add_subparsers(dest='command', required=True)

    lookup = subparsers.add_parser('lookup', help='Look up a timestamp in the dataset')
    lookup.add_argument('--timestamp', required=True)

    high = subparsers.add_parser('high-traffic', help='List high-traffic periods above a threshold')
    high.add_argument('--threshold', type=int, required=True)

    subparsers.add_parser('day-type', help='Compare weekday and weekend average traffic')

    weather = subparsers.add_parser('weather', help='Filter records by weather_main')
    weather.add_argument('--condition', required=True)

    args = parser.parse_args()

    command_columns = {
        'lookup': set(),
        'high-traffic': {'traffic_volume'},
        'day-type': {'traffic_volume'},
        'weather': {'weather_main'},
    }
    df = load_data(Path(args.data), command_columns[args.command])

    if args.command == 'lookup':
        result = query_timestamp(df, args.timestamp)
        print(result.head(5).to_string(index=False))
    elif args.command == 'high-traffic':
        result = query_high_traffic(df, args.threshold)
        print(result.head(10).to_string(index=False))
    elif args.command == 'day-type':
        result = query_day_type(df)
        print(result.to_string(index=False))
    elif args.command == 'weather':
        result = query_weather(df, args.condition)
        print(result.head(10).to_string(index=False))

    logger.info('CLI request completed successfully for command: %s', args.command)


if __name__ == '__main__':
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        logger.error('CLI request failed: %s', exc)
        raise SystemExit(1)
