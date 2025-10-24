
from flask import Flask, render_template, request, redirect, url_for, flash
import os

app = Flask(__name__)
app.secret_key = 'mi_clave_secreta_segura'  # Necesaria para flash messages
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file')
        if not file or not file.filename.endswith('.xlsx'):
            flash("Por favor, suba un archivo de Excel válido.", "danger")
            return redirect(url_for('index'))
        
        # Guardar el archivo si es válido
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)
        flash("Archivo subido correctamente.", "success")
        return redirect(url_for('index'))

    return render_template('index_completo_con_flash.html')

if __name__ == '__main__':
    app.run(debug=True)
