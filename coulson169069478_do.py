

import matplotlib.pyplot as plt 
import numpy as np 
import statsmodels.api as sm 
import pandas as pd 




stata_file = pd.read_stata('EC295Assignment1.dta')
print(stata_file)



checking_ncrimes = stata_file['ncrimes'].dtype
checking_afc = stata_file['age_first_crime'].dtype

print(f"ncrimes: {checking_ncrimes}")
print(f"Age of first crime: {checking_afc}")

print(f"Checking number of crimes format: {stata_file['ncrimes']}")
print(f"Same thing for other: {stata_file['age_first_crime']}")



stata_file['ncrimes'] = stata_file['ncrimes'].astype(int)


afc_hash = {
    '9 and Younger': 9,
    10: 10,
    11: 11,
    12: 12,
    13: 13,
    14: 14,
    15: 15,
    16: 16,
    17: 17
    
}

stata_file['age_first_crime_int'] = stata_file['age_first_crime'].map(afc_hash)

stata_file['age_first_crime_int'] = stata_file['age_first_crime_int'].astype(int)



print(f"afc: {stata_file['age_first_crime_int']}, {stata_file['age_first_crime_int'].dtype}")

print(f"ncrimes: {stata_file['ncrimes']}, {stata_file['ncrimes'].dtype}")




np.random.seed(169069478)
sub_sample = stata_file.sample(frac=0.95, replace=False)
sub_sample = sub_sample.reset_index(drop=True)


number_of_obs, number_of_vars = sub_sample.shape 

print(f"Number of observations: {number_of_obs}")
print(f"Number of variables: {number_of_vars}")


print("\n Variable names: ")
print(list(sub_sample.columns))


print("\n Variable types: ")
print(sub_sample.dtypes)




ncrimes_desc = sub_sample['ncrimes'].describe()
ncrimes_med = sub_sample['ncrimes'].median()

afc_desc = sub_sample['age_first_crime_int'].describe()
afc_med = sub_sample['age_first_crime_int'].median()

print("ncrimes")
print(ncrimes_desc)
print(f"Median:    {ncrimes_med:6f}")
print("\n")


print("age_first_crime")
print(afc_desc)
print(f"Median:    {afc_med:6f}")









Y = sub_sample['ncrimes']
X = sub_sample['age_first_crime_int']

X = sm.add_constant(X)

res = sm.OLS(Y, X).fit()

print(res.summary())

print(f"beta0(Const) and beta1(age_first_crime_int): \n{res.params}")

xbar = sub_sample['age_first_crime_int'].mean()

predicted_crimes = res.predict(pd.DataFrame({
    'const': [1.0],
    'age_first_crime_int': [xbar]
}))[0]

print(f"Average age of first crime: {xbar}")
print(f"Predicted number of crimes for sample average: {predicted_crimes}")


predicted_min = res.predict(pd.DataFrame({
    'const': [1.0],
    'age_first_crime_int': [9]
}))[0]

predicted_max = res.predict(pd.DataFrame({
    'const': [1.0],
    'age_first_crime_int': [17]
}))[0]

print(f"Predicted number of crimes for 9 and under: {predicted_min}")
print(f"Predicted number of crimes for age 17: {predicted_max}")

print(f"Difference between min and max age of first crime: {predicted_min - predicted_max}")


ser = np.sqrt(res.mse_resid)


r2 = res.rsquared

print(f"SER: {ser}")
print(f"R^2: {r2}")

new_sample = sub_sample[sub_sample['ncrimes'] <= 1000].copy()   

new_Y = new_sample['ncrimes']
new_X = sm.add_constant(new_sample['age_first_crime_int'])

new_res = sm.OLS(new_Y, new_X).fit()
print(new_res.summary())


print(f"beta0(Const) and beta1(age_first_crime_int): \n{new_res.params}")
print(f"Original: {res.params}")



beta1_hat = res.params["age_first_crime_int"]


se_beta1 = res.bse['age_first_crime_int']


t_stat = res.tvalues['age_first_crime_int']


p_value = res.pvalues['age_first_crime_int']

deg_free = int(res.df_resid)

if p_value < 0.01:
    decision = "Reject H0"
else:
    decision = "Fail to reject H0"

print(f"Coefficient for X: {beta1_hat}")
print(f"Standard Error: {se_beta1}")
print(f"T-Stat: {t_stat}")
print(f"p-values: {p_value}")
print(f"df: {deg_free}")

print (f"Deciion (p < 0.01): {decision}")




alpha_05 = 0.05
alpha_01 = 0.01 
var = 'age_first_crime_int'

test_b = res.t_test(f"{var} = -6" )

t_stat = float(test_b.tvalue.squeeze())  
p_value = float(test_b.pvalue.squeeze()) 
deg_free = int(res.df_resid)

if p_value < alpha_05:
    decision_5 = "Reject H0"
else:
    decision_5 = "Fail to reject H0"

if p_value < alpha_01:
    decision_1 = "Reject H0"
else:
    decision_1 = "Fail to reject H0"


print(f"Variable tested: {var}")
print(f"df: {deg_free}")
print(f"t-statistic: {t_stat}")
print(f"p-value: {p_value}\n")
print(f"Decision at 5% (p < 0.05): {decision_5}")
print(f"Decision at 1% (p < 0.01): {decision_1}")


deg_free = int(res.df_resid)
alpha = 0.05 

t_crit = 1.65


t_forreal = -2.857

print(f"df: {deg_free}")
print(f"Critical value: {t_crit}")
print(f"t value from part c: {t_forreal}")

if t_forreal > t_crit:
    decision = "Reject H0"
else: 
    decision = "Fail to reject H0"

print(f"result: {decision}")





beta1_hat = res.params['age_first_crime_int']
se_beta1 = res.bse['age_first_crime_int']
deg_free = int(res.df_resid)



t_crit =1.645


conf_int_lower = beta1_hat - t_crit * se_beta1
conf_int_upper = beta1_hat + t_crit * se_beta1


print("90% Confidence Interval for the effect of a one-year increase in age at first crime\n")
print(f"beta1_hat: {beta1_hat}")
print(f"SE(beta1_hat): {se_beta1}")
print(f"df: {deg_free}")
print(f"Critical value (90%): {t_crit}")
print(f"90% CI: ({conf_int_lower}, {conf_int_upper})")




beta1_hat = res.params['age_first_crime_int']
se_beta1 = res.bse['age_first_crime_int']
deg_free = int(res.df_resid)

 
beta_2yr = 2 * beta1_hat
se_2yr = 2 * se_beta1

 
t_crit = 1.96


 
conf_int_lower = beta_2yr - t_crit * se_2yr
conf_int_upper = beta_2yr + t_crit * se_2yr

print("95% Confidence Interval for a TWO-year increase in age at first crime\n")
print(f"Two-year effect estimate: {beta_2yr}")
print(f"SE(two-year effect): {se_2yr}")
print(f"df: {deg_free}")
print(f"Critical value (95%): {t_crit}")
print(f"95% CI: ({conf_int_lower}, {conf_int_upper})")


