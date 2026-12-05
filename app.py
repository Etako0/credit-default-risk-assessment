
import streamlit as st
import pandas as pd
import numpy as np
import cloudpickle

from pathlib import Path


# page configuration
st.set_page_config(
    page_title='Credit Default Risk Assessment',
    layout='wide'
)


# load the trained model package
@st.cache_resource
def load_model():

    model_path = (
        Path(__file__).resolve().parent
        / 'credit_risk_model.pkl'
    )

    with open(model_path, 'rb') as file:
        return cloudpickle.load(file)


model_package = load_model()

model = model_package['model']
threshold = model_package['threshold']
feature_names = model_package['feature_names']
test_metrics = model_package['test_metrics']


# application heading

st.title('Credit Default Risk Assessment')

st.write(
    'Assess the likelihood of a borrower '
    'defaulting on their next repayment.'
)


# sidebar
st.sidebar.header('Model Information')

st.sidebar.write(
    'Algorithm: Gradient Boosting'
)

st.sidebar.write(
    f'Classification threshold: {threshold:.0%}'
)

st.sidebar.write(
    f'Number of input features: {len(feature_names)}'
)


# model performance
st.subheader('Model Performance')

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    'Recall',
    f"{test_metrics['Recall']:.2%}"
)

col2.metric(
    'Precision',
    f"{test_metrics['Precision']:.2%}"
)

col3.metric(
    'Accuracy',
    f"{test_metrics['Accuracy']:.2%}"
)

col4.metric(
    'ROC-AUC',
    f"{test_metrics['ROC-AUC']:.4f}"
)


st.success('Trained model loaded successfully.')

st.divider()

st.info(
    'This application is an academic prototype '
    'and should not be used for automatic '
    'credit approval or rejection.'
)

# Borrower input interface
st.header('Borrower Risk Assessment')

st.write(
    'Enter the borrower information and '
    'six months of financial history below.'
)


# Category mappings
sex_options = {
    1: 'Male',
    2: 'Female'
}

education_options = {
    1: 'Graduate School',
    2: 'University',
    3: 'High School',
    4: 'Others',
    5: 'Unknown'
}

marriage_options = {
    0: 'Unknown',
    1: 'Married',
    2: 'Single',
    3: 'Others'
}

repayment_options = {
    -2: 'Status -2 (Undocumented)',
    -1: 'Paid duly',
    0: 'Status 0 (Undocumented)',
    1: '1 month delay',
    2: '2 months delay',
    3: '3 months delay',
    4: '4 months delay',
    5: '5 months delay',
    6: '6 months delay',
    7: '7 months delay',
    8: '8 months delay'
}


# Borrower assessment form
with st.form('borrower_form'):

    borrower_data = {}

    # Section 1: Borrower information
    st.subheader('1. Borrower Information')

    col1, col2 = st.columns(2)

    with col1:

        borrower_data['LIMIT_BAL'] = st.number_input(
            'Credit Limit (NT$)',
            min_value=0.0,
            value=150000.0,
            step=10000.0
        )

        borrower_data['AGE'] = st.number_input(
            'Age',
            min_value=21,
            max_value=79,
            value=35
        )

        borrower_data['SEX'] = st.selectbox(
            'Sex',
            options=list(sex_options.keys()),
            format_func=lambda x: sex_options[x]
        )

    with col2:

        borrower_data['EDUCATION'] = st.selectbox(
            'Education Level',
            options=list(education_options.keys()),
            format_func=lambda x: education_options[x]
        )

        borrower_data['MARRIAGE'] = st.selectbox(
            'Marital Status',
            options=list(marriage_options.keys()),
            format_func=lambda x: marriage_options[x]
        )


    # Section 2: Repayment history
    with st.expander('2. Repayment History'):

        repayment_features = [
            'PAY_0', 'PAY_2', 'PAY_3',
            'PAY_4', 'PAY_5', 'PAY_6'
        ]

        months = [
            'September', 'August', 'July',
            'June', 'May', 'April'
        ]

        col1, col2 = st.columns(2)

        for i, (feature, month) in enumerate(
            zip(repayment_features, months)
        ):

            options = list(repayment_options.keys())

            if feature in ['PAY_5', 'PAY_6']:
                options.remove(1)

            column = col1 if i < 3 else col2

            with column:

                borrower_data[feature] = st.selectbox(
                    f'{month} Repayment Status',
                    options=options,
                    index=options.index(0),
                    format_func=lambda x: repayment_options[x],
                    key=feature
                )


    # Section 3: Bill statement amounts
    with st.expander('3. Bill Statement Amounts'):

        col1, col2 = st.columns(2)

        for i, month in enumerate(months):

            feature = f'BILL_AMT{i + 1}'

            column = col1 if i < 3 else col2

            with column:

                borrower_data[feature] = st.number_input(
                    f'{month} Bill Amount (NT$)',
                    value=0.0,
                    step=1000.0,
                    key=feature
                )


    # Section 4: Previous payment amounts
    with st.expander('4. Previous Payment Amounts'):

        col1, col2 = st.columns(2)

        for i, month in enumerate(months):

            feature = f'PAY_AMT{i + 1}'

            column = col1 if i < 3 else col2

            with column:

                borrower_data[feature] = st.number_input(
                    f'{month} Payment Amount (NT$)',
                    min_value=0.0,
                    value=0.0,
                    step=1000.0,
                    key=feature
                )


    submitted = st.form_submit_button(
        'Assess Default Risk',
        use_container_width=True
    )




# Default risk prediction
if submitted:

    # Convert borrower information into a DataFrame
    input_df = pd.DataFrame(
        [borrower_data],
        columns=feature_names
    )

    # Predict the probability of default
    default_probability = model.predict_proba(
        input_df
    )[0, 1]

    # Apply the optimised classification threshold
    prediction = int(
        default_probability >= threshold
    )

    # Display prediction results
    st.divider()

    st.header('Risk Assessment Results')

    col1, col2 = st.columns(2)

    col1.metric(
        'Estimated Default Probability',
        f'{default_probability:.2%}'
    )

    col2.metric(
        'Classification Threshold',
        f'{threshold:.0%}'
    )

    st.progress(float(default_probability))

    if prediction == 1:

        st.error(
            'Elevated Default Risk'
        )

        st.write(
            'Predicted Class: 1 (Default)'
        )

        st.write(
            'The estimated default probability '
            'meets or exceeds the classification threshold. '
            'Further credit assessment is recommended.'
        )

    else:

        st.success(
            'Lower Default Risk'
        )

        st.write(
            'Predicted Class: 0 (Non-default)'
        )

        st.write(
            'The estimated default probability '
            'is below the classification threshold.'
        )

    # Display submitted borrower information
    with st.expander('View Submitted Borrower Information'):

        st.dataframe(input_df)

    st.caption(
        'Predictions are based on historical Taiwanese '
        'credit card data from 2005. The model has not '
        'been validated for Ghanaian microfinance borrowers. '
        'Predictions should support, not replace, '
        'professional credit assessment.'
    )

