import json

class DataLogger:
    def __init__(self):
        self.data = []

    def log_frame(self, frame_id, joints_data):
        self.data.append({
            "frame": frame_id,
            "joints": joints_data
        })

    def save_json(self, filename="motion_data.json"):
        with open(filename, "w") as f:
            json.dump(self.data, f, indent=4)
