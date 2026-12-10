import asyncio
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)


def main():
    real_stdout = sys.stdout
    try:
        if len(sys.argv) < 2 or not os.path.exists(sys.argv[1]):
            print(json.dumps({"status": "error", "message": "Payload JSON file argument missing."}))
            return

        with open(sys.argv[1], "r", encoding="utf-8") as f:
            raw_input = f.read()

        if not raw_input.strip():
            print(json.dumps({"status": "error", "message": "Empty prediction payload."}))
            return

        payload_dict = json.loads(raw_input)

        # Redirect stdout -> stderr while importing PyMuPDF/api_server so deprecation warnings never pollute JSON
        sys.stdout = sys.stderr
        from api_server import PredictData, predict_endpoint

        payload = PredictData(**payload_dict)
        result = asyncio.run(predict_endpoint(payload))
        sys.stdout = real_stdout
        print(json.dumps(result))
    except Exception as e:
        sys.stdout = real_stdout
        print(json.dumps({"status": "error", "message": str(e)}))


if __name__ == "__main__":
    main()
