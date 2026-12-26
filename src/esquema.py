"""Raw input schema of one transaction (the IEEE-CIS columns, before feature engineering).

The API validates every request against this schema. A field that is not sent
is treated exactly like a field sent as null: it becomes NaN, which is what a
missing value was at training time. Nothing is filled with 0.
"""

import math

# Numeric raw columns (float or int in the source CSV files).
NUMERICAS = (
    ['TransactionAmt', 'card1', 'card2', 'card3', 'card5', 'addr1', 'addr2', 'dist1', 'dist2']
    + [f'C{i}' for i in range(1, 15)]
    + [f'D{i}' for i in range(1, 16)]
    + [f'V{i}' for i in range(1, 340)]
    + [f'id_{i:02d}' for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 17, 18, 19, 20, 21, 22, 24, 25, 26, 32)]
)

# Text raw columns.
CATEGORICAS = (
    ['ProductCD', 'card4', 'card6', 'P_emaildomain', 'R_emaildomain']
    + [f'M{i}' for i in range(1, 10)]
    + [f'id_{i}' for i in (12, 15, 16, 23, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38)]
    + ['DeviceType', 'DeviceInfo']
)

# Never null in the training data, so the API refuses to guess them.
OBLIGATORIOS = ['TransactionDT', 'TransactionAmt', 'ProductCD', 'card1']

# Optional, never used as a feature: TransactionID only labels the log line.
CAMPOS = ['TransactionID', 'TransactionDT'] + NUMERICAS + CATEGORICAS

MAX_TEXTO = 100                # longest category accepted, in characters
MAX_ID = 2 ** 63 - 1
TEXTOS_NULOS = {'', 'nan', 'null', 'none'}


class TransaccionInvalida(ValueError):
    """The request cannot be scored. `errores` is a list of {'campo', 'problema'}."""

    def __init__(self, errores):
        super().__init__(f"{len(errores)} campo(s) inválido(s)")
        self.errores = errores


def _numero(valor):
    """Finite float, or raises ValueError with the reason (bools and text are not numbers)."""
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise ValueError("debe ser un número (o null)")
    try:
        numero = float(valor)
    except OverflowError:
        raise ValueError("número fuera de rango") from None
    if not math.isfinite(numero):
        raise ValueError("debe ser un número finito (usa null si falta)")
    return numero


def _texto(valor):
    """Clean category, or None when the text means 'missing'."""
    if not isinstance(valor, str):
        raise ValueError("debe ser texto (o null)")
    if len(valor) > MAX_TEXTO:
        raise ValueError(f"texto de más de {MAX_TEXTO} caracteres")
    try:
        valor.encode('utf-8')
    except UnicodeEncodeError:
        raise ValueError("texto con caracteres inválidos") from None
    limpio = valor.strip()
    return None if limpio.lower() in TEXTOS_NULOS else limpio


def validar_transaccion(datos):
    """Check one raw transaction and return what the model needs.

    Returns (fila, transaction_id, omitidos, ignorados):
      fila            dict with every schema column; absent or null -> None
      transaction_id  int or None
      omitidos        schema fields that were not sent (scored as null)
      ignorados       how many keys are not part of the schema (they are dropped)

    Raises TransaccionInvalida listing every problem at once.
    """
    errores = []

    def error(campo, problema):
        errores.append({'campo': campo, 'problema': problema})

    fila = {}
    for campo in ['TransactionDT'] + NUMERICAS:
        valor = datos.get(campo)
        if valor is None:
            fila[campo] = None
            continue
        try:
            fila[campo] = _numero(valor)
        except ValueError as e:
            fila[campo] = None
            error(campo, str(e))

    for campo in CATEGORICAS:
        valor = datos.get(campo)
        if valor is None:
            fila[campo] = None
            continue
        try:
            fila[campo] = _texto(valor)
        except ValueError as e:
            fila[campo] = None
            error(campo, str(e))

    con_error = {e['campo'] for e in errores}
    for campo in OBLIGATORIOS:
        if fila[campo] is None and campo not in con_error:
            error(campo, "campo obligatorio: falta o es null")
    if fila['TransactionAmt'] is not None and fila['TransactionAmt'] <= 0:
        error('TransactionAmt', "el monto debe ser mayor que 0")
    if fila['TransactionDT'] is not None and fila['TransactionDT'] < 0:
        error('TransactionDT', "debe ser mayor o igual que 0 (segundos desde el inicio del periodo)")

    transaction_id = datos.get('TransactionID')
    if transaction_id is not None and (
            isinstance(transaction_id, bool) or not isinstance(transaction_id, int)
            or not 0 <= transaction_id <= MAX_ID):
        error('TransactionID', "debe ser un entero no negativo (o null)")
        transaction_id = None

    if errores:
        raise TransaccionInvalida(errores)

    omitidos = [c for c in NUMERICAS + CATEGORICAS if c not in datos]
    conocidos = set(CAMPOS)
    ignorados = sum(1 for clave in datos if clave not in conocidos)
    return fila, transaction_id, omitidos, ignorados
