import pandas as pd

df = pd.read_csv('deviance_results.csv')

model_deviance_cols = [x for x in df.columns if 'model_dev_exp' in x]
df_result = df[model_deviance_cols].mean(axis=0).sort_values(ascending=False)
print('Model level deviance explained')
print(df_result)

pred_deviance_add_cols = [x for x in df.columns if x.startswith('full_model_') and x.endswith('_add')]
df_result = df[pred_deviance_add_cols].mean(axis=0).sort_values(ascending=False)
print('Predictor level deviance explained (add)')
print(df_result)

pred_deviance_drop_cols = [x for x in df.columns if x.startswith('full_model_') and x.endswith('_drop')]
df_result = df[pred_deviance_drop_cols].mean(axis=0).sort_values(ascending=False)
print('Predictor level deviance explained (drop)')
print(df_result)