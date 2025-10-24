# Proyecto Flask con PyCaret

Aplicación web que permite subir archivos Excel, aplicar modelos de clasificación con PyCaret, y mostrar resultados con visualizaciones.

## Estructura

- `app.py`: Aplicación principal Flask.
- `templates/`: Contiene los archivos HTML (`index_completo_con_flash.html`, `results.html`).
- `static/`: Carpeta para gráficos como AUC y matriz de confusión.
- `uploads/`: Carpeta donde se guardan los archivos Excel subidos.
- `app_flash_demo.py`: Versión básica solo para validación de subida de archivos.

## Requisitos

Ver archivo `requirements.txt`.

## Ejecutar localmente

```bash
pip install -r requirements.txt
python app.py

***********************************
# Navigate to the project directory
cd C:\Users\User\Desktop\U_2024_2\DISEÑO_INVESTIGACION\InvestigacionModeloP\Proyectopruebas

# Activate the virtual environment
myenv\Scripts\activate

# Install openpyxl
pip install openpyxl

# Verify the installation
pip show openpyxl

# Run your script
python c:\Users\User\Desktop\U_2024_2\DISEÑO_INVESTIGACION\InvestigacionModeloP\Proyectopruebas\app.py