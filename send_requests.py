import json
import urllib.error
import urllib.request

BASE_URL = "http://127.0.0.1:8000"

machines = [
    {"unit_id": "M20001", "air_temp_k": 300.2, "process_temp_k": 310.1,
     "rotational_speed_rpm": 1500, "torque_nm": 40.0, "tool_wear_min": 50},
    {"unit_id": "M20002", "air_temp_k": 298.5, "process_temp_k": 308.9,
     "rotational_speed_rpm": 1420, "torque_nm": 62.0, "tool_wear_min": 220},
    {"unit_id": "M20003", "air_temp_k": 299.8, "process_temp_k": 309.9,
     "rotational_speed_rpm": 2500, "torque_nm": 12.0, "tool_wear_min": 30},
]


def post(payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/predict",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


print("=== 4b: three machines ===")
for m in machines:
    payload = {k: v for k, v in m.items() if k != "unit_id"}  # unit_id is not a feature
    status, body = post(payload)
    print(f"{m['unit_id']}: status={status} response={body}")

print()
print("=== 4c: only air_temp_k ===")
status, body = post({"air_temp_k": 300.2})
print(f"status={status}")
print(body)
