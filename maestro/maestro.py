import socket
import cv2
import numpy as np
import time
import threading
import os
import pickle
import datetime
import shutil

# ──────────────────────────────────────────────
# CONFIGURACIÓN DE ESCLAVOS
# ──────────────────────────────────────────────
NODOS = [
    ('10.211.108.204', 6000, 'grayscale'),
    ("10.211.108.96", 6001, 'blur'),
    ('esclavo3', 6002, 'edges')
]

INPUT_DIR = "/app/input"
OUTPUT_DIR = "/app/output"
RECHAZADOS_DIR = "/app/rechazados"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RECHAZADOS_DIR, exist_ok=True)

# ──────────────────────────────────────────────
# LIMITES DEL SISTEMA (ROBUSTOS)
# ──────────────────────────────────────────────
MAX_IMAGENES = 15
MAX_TAMANIO_MB = 6
MAX_RESOLUCION = 3000
EXTENSIONES_VALIDAS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')


# ──────────────────────────────────────────────
# REGISTRO DE RECHAZOS
# ──────────────────────────────────────────────
def registrar_rechazo(nombre, motivo, extra=""):
    ruta_log = os.path.join(RECHAZADOS_DIR, "rechazados.log")
    fecha = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(ruta_log, "a") as log:
        log.write(f"[{fecha}] ARCHIVO: {nombre} | MOTIVO: {motivo} {extra}\n")


def mover_archivo(origen, destino):
    """
    Mueve un archivo entre volúmenes diferentes (Docker fix).
    Copia el archivo y luego elimina el original para evitar el error:
    'OSError: Invalid cross-device link'
    """
    try:
        os.makedirs(os.path.dirname(destino), exist_ok=True)
        shutil.copy2(origen, destino)
        os.remove(origen)
    except Exception as e:
        print(f"⚠️ Error moviendo archivo: {e}")


# ──────────────────────────────────────────────
# VALIDACIÓN DE IMAGEN
# ──────────────────────────────────────────────
def validar_archivo(nombre, ruta_absoluta):
    destino = os.path.join(RECHAZADOS_DIR, nombre)

    # extensión válida
    if not nombre.lower().endswith(EXTENSIONES_VALIDAS):
        registrar_rechazo(nombre, "Extensión no permitida")
        print(f"⚠️ Formato no válido → movido a rechazados: {nombre}")
        mover_archivo(ruta_absoluta, destino)
        return False

    # tamaño máximo
    size_mb = os.path.getsize(ruta_absoluta) / (1024 * 1024)
    if size_mb > MAX_TAMANIO_MB:
        registrar_rechazo(nombre, "Tamaño excede el límite", f"({size_mb:.2f} MB)")
        print(f"⚠️ Muy pesada ({size_mb:.2f} MB) → movida a rechazados: {nombre}")
        mover_archivo(ruta_absoluta, destino)
        return False

    # integridad
    img = cv2.imread(ruta_absoluta)
    if img is None:
        registrar_rechazo(nombre, "Archivo corrupto o ilegible")
        print(f"⚠️ Imagen corrupta → movida a rechazados: {nombre}")
        mover_archivo(ruta_absoluta, destino)
        return False

    # resolución
    h, w = img.shape[:2]
    if h > MAX_RESOLUCION or w > MAX_RESOLUCION:
        registrar_rechazo(nombre, "Resolución demasiado grande", f"({w}x{h})")
        print(f"⚠️ Resolución muy grande ({w}x{h}) → movida a rechazados: {nombre}")
        mover_archivo(ruta_absoluta, destino)
        return False

    return True


# ──────────────────────────────────────────────
# ENVÍO + RECEPCIÓN USANDO HILOS
# ──────────────────────────────────────────────
def enviar_y_recibir(ip, port, filtro, fragmento, resultados, index):
    hilo = threading.get_ident()
    print(f"🧵 [HILO {hilo}] → Enviando fragmento {index} al nodo {port} ({filtro})")

    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.connect((ip, port))

        _, buffer = cv2.imencode('.jpg', fragmento)
        paquete = pickle.dumps({'img': buffer.tobytes(), 'filtro': filtro})
        longitud = len(paquete)

        s.sendall(longitud.to_bytes(8, 'big'))
        s.sendall(paquete)

        data = b""
        while True:
            packet = s.recv(4096)
            if not packet:
                break
            data += packet

        s.close()

        if not data:
            print(f"❌ [HILO {hilo}] Nodo {port} no devolvió datos")
            resultados[index] = np.zeros_like(fragmento)
            return

        imagen = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        resultados[index] = imagen
        print(f"✅ [HILO {hilo}] Fragmento {index} procesado correctamente")

    except Exception as e:
        print(f"🔥 [HILO {hilo}] Error con nodo {port}: {e}")
        resultados[index] = np.zeros_like(fragmento)


# ──────────────────────────────────────────────
# PROCESAR TODAS LAS IMÁGENES (SJF)
# ──────────────────────────────────────────────
def procesar_todas():
    archivos = [f for f in os.listdir(INPUT_DIR)
                if f.lower().endswith(EXTENSIONES_VALIDAS)]

    if not archivos:
        print("⚠️ No hay imágenes válidas en /input.")
        return

    # Ordenar por tamaño → SJF
    archivos.sort(key=lambda f: os.path.getsize(os.path.join(INPUT_DIR, f)))

    if len(archivos) > MAX_IMAGENES:
        print(f"⚠️ Se procesarán solo las primeras {MAX_IMAGENES} imágenes (SJF).")
        archivos = archivos[:MAX_IMAGENES]

    archivos_validos = []
    for archivo in archivos:
        ruta = os.path.join(INPUT_DIR, archivo)
        if validar_archivo(archivo, ruta):
            archivos_validos.append(archivo)

    if not archivos_validos:
        print("❌ Ninguna imagen válida después de validaciones.")
        return

    procesadas = 0

    for archivo in archivos_validos:
        ruta = os.path.join(INPUT_DIR, archivo)

        print("\n======================================")
        print(f"🔄 Procesando imagen: {archivo}")
        print("======================================")

        img = cv2.imread(ruta)
        if img is None:
            print(f"❌ No se pudo leer la imagen {archivo}, se omite.")
            continue

        partes = np.array_split(img, len(NODOS), axis=0)

        resultados = [None] * len(NODOS)
        hilos = []

        inicio = time.time()

        for i, (ip, port, filtro) in enumerate(NODOS):
            hilo = threading.Thread(
                target=enviar_y_recibir,
                args=(ip, port, filtro, partes[i], resultados, i)
            )
            hilo.start()
            hilos.append(hilo)

        for h in hilos:
            h.join()

        final = np.vstack(resultados)
        salida = os.path.join(OUTPUT_DIR, f"resultado_{archivo}")
        cv2.imwrite(salida, final)

        procesadas += 1
        print(f"🎉 Imagen lista → {salida}")
        print(f"⏱ Tiempo: {round(time.time() - inicio, 2)} s")

    # Resumen
    print("\n--------------------------------------")
    print("📊 RESUMEN DE PROCESAMIENTO")
    print("--------------------------------------")
    print(f"✔ Imágenes procesadas: {procesadas}")
    print(f"❌ Imágenes rechazadas: (ver /rechazados/rechazados.log)")
    print("--------------------------------------")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
if __name__ == "__main__":
    procesar_todas()
