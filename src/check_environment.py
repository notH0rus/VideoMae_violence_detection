"""
check_environment.py
=====================
Etapa 0 - Verificación del entorno de trabajo para el proyecto de tesis:
"Influencia del Fine-Tuning en VideoMAE-base-finetuned-kinetics para la
detección automática de violencia en video".

Qué hace este script:
  1. Verifica si PyTorch detecta la GPU (torch.cuda.is_available()).
  2. Imprime el nombre de la GPU y la VRAM total disponible (real, no la
     nominal de fábrica) para confirmar si tu RTX 3060 es de 8GB o 12GB.
  3. Carga MCG-NJU/videomae-base-finetuned-kinetics (VideoMAEForVideoClassification
     + VideoMAEImageProcessor) SOLO en CPU, únicamente para confirmar que el
     modelo descarga y carga sin errores (no se hace inferencia real aquí).
  4. Imprime el número total de parámetros y cuántos son entrenables por
     defecto (esto último te servirá como línea base antes de decidir, en
     una etapa futura, qué capas congelar/descongelar para el Fine-Tuning).

Uso:
    python check_environment.py
"""

import sys


def print_section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def check_python_version() -> None:
    print_section("1. VERSIÓN DE PYTHON")
    version = sys.version.split()[0]
    print(f"Python detectado: {version}")
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 10):
        print("⚠️  ADVERTENCIA: se recomienda Python 3.10 o superior.")
    else:
        print("✅ Versión de Python OK (>= 3.10).")


def check_gpu():
    print_section("2. DETECCIÓN DE GPU (PyTorch / CUDA)")
    try:
        import torch
    except ImportError:
        print("❌ ERROR: PyTorch no está instalado. Instálalo antes de continuar")
        print("   (ver instrucciones en requirements.txt / README.md).")
        return None

    print(f"Versión de PyTorch instalada: {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"¿CUDA disponible?: {cuda_available}")

    if not cuda_available:
        print("❌ PyTorch NO detecta ninguna GPU con CUDA.")
        print("   Posibles causas: instalaste la build CPU-only de torch,")
        print("   drivers NVIDIA desactualizados, o no hay GPU visible.")
        print("   Revisa 'nvidia-smi' en tu terminal y reinstala torch con CUDA")
        print("   siguiendo https://pytorch.org/get-started/locally/")
        return None

    print(f"Versión de CUDA usada por PyTorch: {torch.version.cuda}")

    device_count = torch.cuda.device_count()
    print(f"Número de GPUs detectadas: {device_count}")

    for i in range(device_count):
        name = torch.cuda.get_device_name(i)
        props = torch.cuda.get_device_properties(i)
        total_vram_gb = props.total_memory / (1024**3)
        print(f"\n  GPU {i}: {name}")
        print(f"    VRAM total real: {total_vram_gb:.2f} GB")
        if total_vram_gb < 9:
            print("    -> Corresponde a la variante de 8GB de la RTX 3060.")
        elif total_vram_gb < 13:
            print("    -> Corresponde a la variante de 12GB de la RTX 3060.")
        else:
            print(
                "    -> VRAM fuera del rango típico esperado para RTX 3060; verifica el modelo de GPU."
            )
        print(
            f"    Capacidad de cómputo (compute capability): {props.major}.{props.minor}"
        )

    print("\n✅ GPU detectada correctamente por PyTorch.")
    return torch


def check_model_loading(torch_module):
    print_section("3. CARGA DEL MODELO VideoMAE (CPU, solo verificación)")

    if torch_module is None:
        print(
            "⚠️  Se omite esta prueba porque PyTorch no está disponible correctamente."
        )
        return

    try:
        from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
    except ImportError:
        print("❌ ERROR: la librería 'transformers' no está instalada.")
        print("   Instálala con: pip install -r requirements.txt")
        return

    model_id = "MCG-NJU/videomae-base-finetuned-kinetics"
    print(f"Descargando/cargando modelo: {model_id}")
    print(
        "(la primera vez puede tardar varios minutos, se descarga desde HuggingFace Hub)"
    )

    try:
        processor = VideoMAEImageProcessor.from_pretrained(model_id)
        print("✅ VideoMAEImageProcessor cargado correctamente.")

        model = VideoMAEForVideoClassification.from_pretrained(model_id)
        model.to("cpu")
        model.eval()
        print("✅ VideoMAEForVideoClassification cargado correctamente en CPU.")
    except Exception as e:
        print(f"❌ ERROR al cargar el modelo o el processor: {e}")
        print(
            "   Verifica tu conexión a internet y que el nombre del modelo sea correcto."
        )
        return

    print_section("4. CONTEO DE PARÁMETROS")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print(f"Parámetros totales:      {total_params:,}")
    print(
        f"Parámetros entrenables:  {trainable_params:,} "
        f"({100 * trainable_params / total_params:.2f}% del total)"
    )
    print(
        f"Parámetros congelados:   {frozen_params:,} "
        f"({100 * frozen_params / total_params:.2f}% del total)"
    )

    print("\nNota: por defecto, HuggingFace carga el modelo con TODOS los")
    print("parámetros como entrenables (requires_grad=True). Esta cifra es")
    print("la línea base de referencia; la estrategia de qué congelar o no")
    print("durante el Fine-Tuning se definirá en una etapa posterior.")


def main():
    print_section("VERIFICACIÓN DE ENTORNO - Etapa 0")
    print("Proyecto: Influencia del Fine-Tuning en VideoMAE para detección")
    print("automática de violencia en video (RWF-2000 / UCF-Crime)")

    check_python_version()
    torch_module = check_gpu()
    check_model_loading(torch_module)

    print_section("RESUMEN")
    print("Revisa arriba que:")
    print(
        "  1) CUDA esté disponible y se identifique correctamente tu RTX 3060 (8GB o 12GB)."
    )
    print("  2) El modelo VideoMAE se haya descargado y cargado sin errores.")
    print("  3) Se haya impreso el conteo de parámetros totales/entrenables.")
    print("\nSi los tres puntos son correctos, el entorno está listo para la Etapa 1.")


if __name__ == "__main__":
    main()
