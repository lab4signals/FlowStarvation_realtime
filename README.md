# Respiratory Cycle Classification System

Sistema de clasificación en tiempo real de ciclos respiratorios usando LSTM.

## Descripción

Este sistema procesa señales de ventilación mecánica desde una base de datos PostgreSQL, extrae ciclos respiratorios válidos y los clasifica según la severidad de la aparación de flow starvation usando un modelo LSTM entrenado. Los resultados clasificados se pueden guardar en archivos Parquet y/o en una base de datos.

## Características principales

- **Procesamiento en tiempo real**: Monitoriza continuamente nuevos registros en la base de datos
- **Clasificación automática**: Usa un modelo LSTM para clasificar ciclos respiratorios
- **Múltiples salidas**: Guarda resultados en Parquet y/o PostgreSQL, a elegir por parte del usuario
- **Filtros configurables**: Permite filtrar por trigger y modo de ventilación
- **Sistema de estado**: Guarda progreso para poder reanudar después de interrupciones

## Requisitos

- Python 3.8+
- PostgreSQL

## Instalación rápida

```bash
# Clonar o descargar el proyecto
cd breath_detector

# Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate

# Instalar dependencias
pip install psycopg2-binary torch pandas numpy scipy
```

## Configuración

Edita el archivo `simple_config.txt` con tus datos:

```
input_database:
    host: tu_servidor
    database: tu_base_datos
    user: tu_usuario
    password: tu_contraseña
    port: 5432

output_database:
    enabled: true
    host: servidor_salida
    database: base_datos_salida
    table_name: classified_cycles
```


## Uso

```bash
python breath_detector.py
```

Para detener el sistema: presiona `Ctrl+C`

## Estructura de archivos

```
breath_detector/
├── breath_detector.py    # Script principal
├── simple_config.txt           # Archivo de configuración
├── best_model.pth              # Modelo LSTM entrenado
├── requirements.txt             # Dependencias python
└── README.md                   # Este archivo
```

## Salidas del sistema

### Archivos Parquet
- `ProcessedBreaths_RT/`: Ciclos procesados sin clasificar
- `ClassifiedBreaths_RT/`: Ciclos clasificados con predicciones

### Base de datos
Tabla postgreSQL `classified_cycles` con todos los ciclos clasificados y sus métricas.

## Logs

El sistema muestra información en tiempo real:
- Registros procesados
- Ciclos extraídos
- Clasificaciones realizadas
- Estadísticas periódicas
