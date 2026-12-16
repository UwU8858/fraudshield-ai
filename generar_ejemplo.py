"""
Genera un ejemplo SINTÉTICO de transacción cruda (JSON) para probar la API.

Los valores están inventados (semilla fija): no proviene de ninguna fila del
dataset de Kaggle IEEE-CIS, cuyas reglas no permiten redistribuirlo. Solo
respeta las columnas y los tipos del esquema (números o texto, con nulos).

Uso: python generar_ejemplo.py
"""
import json
import random

rng = random.Random(42)


def nulo(valor, prob=0.35):
    return None if rng.random() < prob else valor


fila = {
    "TransactionID": 3100001,
    "TransactionDT": 86400 * 40 + 3600 * 14,
    "TransactionAmt": 59.5,
    "ProductCD": "W",
    "card1": 12345,
    "card2": 321.0,
    "card3": 150.0,
    "card4": "visa",
    "card5": 226.0,
    "card6": "debit",
    "addr1": 299.0,
    "addr2": 87.0,
    "dist1": nulo(12.0),
    "dist2": nulo(40.0),
    "P_emaildomain": "gmail.com",
    "R_emaildomain": nulo("gmail.com"),
}
for i in range(1, 15):
    fila[f"C{i}"] = float(rng.randint(0, 3))
for i in range(1, 16):
    fila[f"D{i}"] = nulo(float(rng.randint(0, 400)))
for i in range(1, 10):
    fila[f"M{i}"] = nulo(rng.choice(["T", "F"]))
for i in range(1, 340):
    fila[f"V{i}"] = nulo(float(rng.randint(0, 2)))
for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 17, 18, 19, 20, 21, 22, 24, 25, 26, 32):
    fila[f"id_{i:02d}"] = nulo(float(rng.randint(0, 500)), 0.5)
for i, opciones in {
    12: ["Found", "NotFound"], 15: ["New", "Found", "Unknown"], 16: ["Found", "NotFound"],
    23: ["IP_PROXY:TRANSPARENT"], 27: ["Found", "NotFound"], 28: ["New", "Found"],
    29: ["Found", "NotFound"], 30: ["Windows 10", "Android 9"], 31: ["chrome 70.0", "safari 12.0"],
    33: ["1920x1080", "1366x768"], 34: ["match_status:2"], 35: ["T", "F"], 36: ["T", "F"],
    37: ["T", "F"], 38: ["T", "F"],
}.items():
    fila[f"id_{i}"] = nulo(rng.choice(opciones), 0.5)
fila["DeviceType"] = nulo(rng.choice(["desktop", "mobile"]), 0.4)
fila["DeviceInfo"] = nulo(rng.choice(["Windows", "SM-A515F Build/RP1A"]), 0.4)

with open("ejemplo_transaccion.json", "w") as f:
    json.dump({"datos": fila}, f, indent=2)

print("Ejemplo sintético guardado en ejemplo_transaccion.json")
