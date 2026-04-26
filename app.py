import os
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
from datetime import timedelta

# Für die ETS-Prognose (Holt-Winters)
from statsmodels.tsa.holtwinters import ExponentialSmoothing

app = Flask(__name__)
app.secret_key = "fleischkisten_pro_dashboard_2026"
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'xlsx'}

# Sicherstellen, dass der Upload-Ordner existiert
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def generate_forecast(df, customer, crate_type, weeks_ahead):
    """
    Filtert Daten und berechnet die Prognose mittels Holt-Winters ETS.
    Unterstützt Einzelkunden oder 'ALLE'.
    """
    # Daten filtern
    if customer == "ALLE":
        filtered_df = df[df['Kistentyp'] == crate_type].copy()
    else:
        filtered_df = df[(df['Kunde'] == customer) & (df['Kistentyp'] == crate_type)].copy()
    
    if filtered_df.empty:
        return None, None
        
    # Zeitreihen-Vorbereitung
    filtered_df['Datum'] = pd.to_datetime(filtered_df['Datum'])
    filtered_df = filtered_df.sort_values('Datum')
    
    # Wöchentliche Aggregation
    weekly_data = filtered_df.set_index('Datum').resample('W-MON')['Volumen'].sum().reset_index()
    
    history_dates = weekly_data['Datum'].dt.strftime('%Y-%m-%d').tolist()
    history_volumes = weekly_data['Volumen'].tolist()
    
    n_records = len(history_volumes)
    if n_records == 0:
        return None, None

    # Holt-Winters ETS Logik
    try:
        if n_records >= 8:
            # Trend + Saisonalität
            model = ExponentialSmoothing(
                history_volumes, 
                trend='add', 
                seasonal='add', 
                seasonal_periods=4, 
                initialization_method="estimated"
            )
        elif n_records >= 3:
            # Nur Trend
            model = ExponentialSmoothing(history_volumes, trend='add', seasonal=None)
        else:
            # Einfaches Glätten
            model = ExponentialSmoothing(history_volumes, trend=None, seasonal=None)
            
        fit_model = model.fit()
        raw_forecast = fit_model.forecast(weeks_ahead).tolist()
        forecast_volumes = [max(0, int(round(val))) for val in raw_forecast]
        
    except:
        # Fallback auf Durchschnitt
        avg_vol = sum(history_volumes) / n_records
        forecast_volumes = [round(avg_vol)] * weeks_ahead

    # Zukünftige Zeitstempel
    last_date = weekly_data['Datum'].iloc[-1]
    forecast_dates = [(last_date + timedelta(weeks=i)).strftime('%Y-%m-%d') for i in range(1, weeks_ahead + 1)]
    
    return (history_dates, history_volumes), (forecast_dates, forecast_volumes)

@app.route('/', methods=['GET', 'POST'])
def index():
    customers = []
    crate_types = ['E1', 'E1P', 'E2', 'E3', 'H1', 'INDUSTRIE']
    chart_data = None
    df = None

    # Letzte hochgeladene Datei finden
    uploaded_files = [f for f in os.listdir(app.config['UPLOAD_FOLDER']) if f.endswith('.xlsx')]
    if uploaded_files:
        latest_file = max([os.path.join(app.config['UPLOAD_FOLDER'], f) for f in uploaded_files], key=os.path.getctime)
        try:
            df = pd.read_excel(latest_file)
            df.columns = df.columns.str.strip()
            if 'Kistentyp' in df.columns:
                df['Kistentyp'] = df['Kistentyp'].astype(str).str.upper()
            
            customers = sorted(df['Kunde'].dropna().unique().tolist())
            crate_types_in_data = sorted(df['Kistentyp'].dropna().unique().tolist())
            crate_types = sorted(list(set(crate_types + crate_types_in_data)))
        except Exception as e:
            flash(f"Fehler beim Laden der Excel-Daten: {e}")

    if request.method == 'POST':
        # AKTION: DATEI UPLOAD
        if 'file' in request.files:
            file = request.files['file']
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
                flash('Datei erfolgreich hochgeladen!')
                return redirect(url_for('index'))
        
        # AKTION: PROGNOSE & RANKING
        elif 'customer' in request.form and df is not None:
            selected_customer = request.form.get('customer')
            selected_crate = request.form.get('crate_type').upper()
            forecast_weeks = int(request.form.get('forecast_weeks', 4))
            
            # 1. Daten für das Chart (gewählter Filter)
            history, forecast = generate_forecast(df, selected_customer, selected_crate, forecast_weeks)
            
            # 2. Ranking-Tabelle erstellen (Summe pro Kunde für den Zeitraum)
            table_data = []
            all_unique_customers = df['Kunde'].dropna().unique().tolist()
            
            for cust in all_unique_customers:
                _, cust_forecast = generate_forecast(df, cust, selected_crate, forecast_weeks)
                if cust_forecast:
                    total_vol = sum(cust_forecast[1])
                    if total_vol > 0: # Nur Kunden mit Bedarf anzeigen
                        table_data.append({'name': cust, 'total_volume': total_vol})
            
            # Sortierung (Absteigend als Standard für die Übergabe)
            table_data = sorted(table_data, key=lambda x: x['total_volume'], reverse=True)

            if history and forecast:
                display_name = "Alle Kunden (Gesamt)" if selected_customer == "ALLE" else selected_customer
                chart_data = {
                    'customer': display_name,
                    'crate': selected_crate,
                    'labels': history[0] + forecast[0],
                    'history_data': history[1] + [None] * len(forecast[1]),
                    'forecast_data': [None] * (len(history[1])-1) + [history[1][-1]] + forecast[1],
                    'table_data': table_data,
                    'weeks': forecast_weeks
                }
            else:
                flash(f"Keine ausreichenden Daten für {selected_customer} / {selected_crate}.")

    return render_template('index.html', 
                           customers=customers, 
                           crate_types=crate_types, 
                           chart_data=chart_data, 
                           has_data=df is not None)

if __name__ == '__main__':
    app.run(debug=True, port=5000)