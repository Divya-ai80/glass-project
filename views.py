from django.shortcuts import render
import joblib

# Load model once
model = joblib.load('glass_model.pkl')

# Mapping from numeric class to glass type name
glass_type_map = {
    1: "building_windows_float_processed",
    2: "building_windows_non_float",
    3: "vehicle_windows_float_processed",
    4: "vehicle_windows_non_float",
    5: "containers",
    6: "tableware",
    7: "headlamps"
}

def predict_glass(request):
    context = {}
    if request.method == 'POST':
        try:
            # List of expected feature names
            features = ['RI','Na','Mg','Al','Si','K','Ca','Ba']

            # Collect input values and convert to float
            input_data = []
            for f in features:
                value = request.POST.get(f)
                if value is None or value.strip() == '':
                    raise ValueError(f'Missing value for {f}')
                input_data.append(float(value))
            
            # Predict
            predicted_number = model.predict([input_data])[0]
            predicted_name = glass_type_map.get(predicted_number, "Unknown")

            context['prediction'] = predicted_name

        except ValueError as e:
            context['error'] = f'Invalid input: {e}'
        except Exception as e:
            context['error'] = f'Error: {e}'

    return render(request, 'index.html', context)
