import numpy as np

def expected_losses(posterior, loss):
    return posterior @ loss

def bayes_policy(posterior, loss):
    E_loss = expected_losses(posterior, loss)
    return np.argmin(E_loss, axis=1)

def covid_table(prevalence, sens, spec, drug_cost, qaly_young=60.0, qaly_old=10.0):
    table = []

    p_test_0 = ((1 - sens) * prevalence) / ((1 - sens) * prevalence + spec * (1 - prevalence))

    p_test_1 = (sens * prevalence) / (sens * prevalence + (1 - spec) * (1 - prevalence))

    for test in range(2):
        for age in range(2):
            p_covid = p_test_0 if test == 0 else p_test_1
            qaly = qaly_young if age == 0 else qaly_old
            cost_nothing = qaly * p_covid
            action = 0 if cost_nothing < drug_cost else 1

            table.append([test, age, p_covid, cost_nothing, drug_cost, action])
    
    return table