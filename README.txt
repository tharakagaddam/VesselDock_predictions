Employee Overtime Prediction Databricks App

Files:
- app.py: Streamlit user interface that calls the model serving endpoint.
- requirements.txt: Python dependencies.
- app.yaml: App start command.

Before deploying:
1. In Databricks Apps, open the existing app named `logistic`.
2. Under Settings > Resources, add a Serving endpoint resource.
3. Select `employee-overtime-predictor`.
4. Grant `Can query` permission.
5. Set the resource key/environment variable to SERVING_ENDPOINT if prompted.
   If the UI creates a different environment variable name, update app.py to use that name.
6. Upload these files into a workspace folder, then click Deploy on the app and select that folder.
7. After deployment, open the app URL and test a prediction.

Important:
- The input feature names must match the model signature.
- The `work_day_of_week` numbering must match the encoding used during training.
- Prediction 0 means no overtime record predicted, not confirmed absence of overtime.
