import os
import sys
import json
import asyncio
import warnings

warnings.filterwarnings("ignore")

# Ensure models/ is importable regardless of current working directory
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from api_server import TrainingData, train_endpoint


def main():
    try:
        if len(sys.argv) < 2 or not os.path.exists(sys.argv[1]):
            print(json.dumps({"status": "error", "message": "Payload JSON file argument missing."}))
            return

        with open(sys.argv[1], "r", encoding="utf-8") as f:
            raw_input = f.read()

        if not raw_input.strip():
            print(json.dumps({"status": "error", "message": "Empty training payload."}))
            return

        payload_dict = json.loads(raw_input)
        payload = TrainingData(**payload_dict)
        result = asyncio.run(train_endpoint(payload))
        print(json.dumps(result))
    except Exception as e:
        print(json.dumps({"status": "error", "message": str(e)}))


if __name__ == "__main__":
    main()
