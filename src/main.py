import config as cf
import load as ld
import model as md
import preprocessing as pp

df = ld.load_data(cf.data_path)
print(ld.validate_data(df, cf.feature_list, cf.target_column))

X = df[cf.feature_list]
Y = df[cf.target_column]

split = pp.split_data(df, cf.feature_list, cf.target_column, cf.random_state)


raw_model = md.build_model(pp.build_preprocessor(), cf.random_state)
fitted_model = md.train_model(raw_model, split["X_train"], split["Y_train"])


eval_valid = md.evaluate_model(fitted_model, split["X_valid"], split["Y_valid"])
eval_test = md.evaluate_model(fitted_model, split["X_test"], split["Y_test"])

print(f"Validation Split Evaluation: {eval_valid}")
print(f"Test Split Evaluation: {eval_test}")

md.save_model(fitted_model, cf.model_output_path)
