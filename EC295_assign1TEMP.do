clear
set more off
cap log close

cd "INSERT THE PATH TO THE FOLDER WHERE YOU STORE THE DATA"


log using "INSERT YOUR LAST NAME AND STUDENT NUMBER HERE.log", replace

use "EC295Assignment1.dta", clear
set seed INSERT YOUR STUDENT NUMBER HERE
sample 95

*Insert your stata commands below here










*Insert your stata commands above here


log close

