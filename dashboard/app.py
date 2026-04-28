# --- Library imports ---
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__),'..','src')))
from predict import ChurnPredictor

# --- Application definition ---
# •Configuration
st.set_page_config(page_title='Churn prediction and strategy dashboard—Telco dataset—',layout='wide',page_icon='📊')

@st.cache_resource
def load_engine() -> ChurnPredictor:
    """Loads the 'ChurnPredictor' engine once for performance."""
    return ChurnPredictor()

predictor = load_engine()



# •CSS styling
st.markdown("""<style>
               [data-testid='stMetricValue'] { font-size: 2rem; color: #1F77B4; }
               [data-testid='metric-container'] { background-color: #FFFFFF; border: 1px solid #E6E9EF; padding: 20px; border-radius: 15px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
               </style>""",unsafe_allow_html=True)



# •Sidebar: inputs
with st.sidebar:
    st.header('👤 •Customer profile')
    gender = st.selectbox('Gender',['Male','Female'])
    senior = st.selectbox('Senior citizen',['No','Yes'])
    partner = st.selectbox('Partner',['No','Yes'])
    dependents = st.selectbox('Dependents',['No','Yes'])
    tenure = st.slider('Tenure (months)',0,72,12)

    st.header('🌐 •Services and contract')
    phone = st.selectbox('Phone service',['No','Yes'])
    internet = st.selectbox('Internet service',['Fiber optic','DSL','No'])
    contract = st.selectbox('Contract type',['Month-to-month','One year','Two year'])
    payment = st.selectbox('Payment method',['Electronic check','Mailed check','Bank transfer','Credit card'])
    paperless = st.selectbox('Paperless billing',['No','Yes'])
    monthly_charges = st.number_input('Monthly charges ($)',18.0,120.0,65.0)

    with st.expander('🛠️ •Additional services'):
        if phone == 'No':
            multiple = 'No phone service'
            st.caption('📌 Phone services disabled (no phone)')
        else:
            multiple = st.selectbox('Multiple lines',['No','Yes'])
        st.markdown('---')
        if internet == 'No':
            security = backup = protection = tech = tv = movies = 'No internet service'
            st.caption('📌 Internet services disabled (no internet)')
        else:
            security = st.selectbox('Online security',['No','Yes'])
            backup = st.selectbox('Online backup',['No','Yes'])
            protection = st.selectbox('Device protection',['No','Yes'])
            tech = st.selectbox('Technology support',['No','Yes'])
            tv = st.selectbox('Streaming TV',['No','Yes'])
            movies = st.selectbox('Streaming movies',['No','Yes'])



# •Prediction logic
def create_customer_dataframe(contract_type: str,customer_tenure: int) -> pd.DataFrame:
    """Constructs a DataFrame matching the model's feature space."""
    return pd.DataFrame([{'gender': gender,
                          'SeniorCitizen': senior,
                          'Partner': partner,
                          'Dependents': dependents,
                          'tenure': customer_tenure,
                          'PhoneService': phone,
                          'MultipleLines': multiple,
                          'InternetService': internet,
                          'OnlineSecurity': security,
                          'OnlineBackup': backup,
                          'DeviceProtection': protection,
                          'TechSupport': tech,
                          'StreamingTV': tv,
                          'StreamingMovies': movies,
                          'Contract': contract_type,
                          'PaperlessBilling': paperless,
                          'PaymentMethod': payment,
                          'MonthlyCharges': monthly_charges,
                          'TotalCharges': monthly_charges*customer_tenure}])

# - Calculate churn probability for the current profile
dataframe_current_profile = create_customer_dataframe(contract,tenure)
probability_current_profile = predictor.predict_probabilities(dataframe_current_profile)[0]



# •Main dashboard
st.title('📊 •Churn intelligence and strategy dashboard')
st.markdown('---')

column_left, column_right = st.columns([1,2])

with column_left:
    st.subheader('🎯 •Risk score')
    figure = go.Figure(go.Indicator(mode='gauge+number',
                                    value=probability_current_profile*100,
                                    number={'suffix': '%'},
                                    gauge={'axis': {'range': [0,100]},'bar': {'color': '#31333F'},'steps': [{'range': [0,30],'color': '#2ECC71'},{'range': [30,70],'color': '#F1C40F'},{'range': [70,100],'color': '#E74C3C'}]}))
    figure.update_layout(height=300,margin=dict(l=20,r=20,t=50,b=20))
    st.plotly_chart(figure,use_container_width=True)
    st.metric('Revenue at risk (monthly)',f'${probability_current_profile*monthly_charges:.2f}')

    # - Financial metrics
    revenue_at_risk = probability_current_profile*monthly_charges
    st.metric('Revenue at risk (monthly)',f'${revenue_at_risk:.2f}')

    # - Customer Lifetime Value (CLV) estimation
    expected_lifespan = 1/(probability_current_profile+0.01) # Division by zero avoided with '+0.01'
    clv = expected_lifespan*monthly_charges
    st.metric('Estimated Customer Lifetime Value (CLV)',f'${clv:.2f}',help='Expected total revenue based on current churn risk')

with column_right:
    st.subheader('💡 •Strategic simulator')
    scenarios = ['Month-to-month','One year','Two year']
    results = [predictor.predict_probabilities(create_customer_dataframe(scenario,tenure))[0]*100 for scenario in scenarios]
    figure_simulation = go.Figure(data=[go.Bar(x=scenarios,y=results,marker_color=['#E74C3C' if scenario == contract else '#D3D3D3' for scenario in scenarios])])
    figure_simulation.update_layout(title='Contract type impact on risk',yaxis_title='Churn risk (%)')
    st.plotly_chart(figure_simulation,use_container_width=True)



# •Factor analysis and recommendations
st.markdown('---')
st.subheader('🔎 •Prescriptive analysis: why this score?')
column_aggravating, column_protecting, column_actions = st.columns(3)

with column_aggravating:
    st.info('**Aggravating factors**')
    if contract == 'Month-to-month': 
        st.write('❌ **Short-term contract**: high flexibility increases churn risk')
    if internet == 'Fiber optic': 
        st.write('❌ **Fiber optic service**: historically associated with higher instability')
    if monthly_charges > 70: 
        st.write('❌ **Pricing**: monthly charges are above the market average')

with column_protecting:
    st.success('**Protecting factors**')
    if tenure > 24: 
        st.write('✅ **Customer loyalty**: high seniority (+24 months)')
    if partner == 'Yes': 
        st.write('✅ **Household stability**: multi-person household profile')
    if senior == 'No': 
        st.write('✅ **Demographic**: non-senior profile (statistically more loyal)')

with column_actions:
    st.warning('**Strategic recommendations**')
    
    # - Dynamic discount simulator
    st.write('**Simulate a retention offer:**')
    discount_percent = st.slider('Discount (%)',0,50,0,step=5)
    
    if discount_percent > 0:
        # - Create a simulated profile with reduced charges
        simulated_charges = monthly_charges*(1-discount_percent/100)
        simulated_dataframe = create_customer_dataframe(contract,tenure)
        simulated_dataframe['MonthlyCharges'] = simulated_charges
        
        simulated_probability = predictor.predict_probabilities(simulated_dataframe)[0]
        reduction = (probability_current_profile-simulated_probability)*100
        
        st.write(f'📉 •New risk: **{simulated_probability*100:.1f}%**')
        st.write(f'✨ •Risk reduction: **-{reduction:.1f}%**')
        st.markdown("---")

    # - Standard recommendations
    if probability_current_profile > 0.5:
        st.write('👉 **Migration**: propose a one-year contract')
        st.write('👉 **Priority**: high-touch human interaction required')
    else:
        st.write('👉 **Upselling**: propose a loyalty program')



# •Batch processing
with st.expander('📁 •Batch analysis (massive customer review)'):
    uploaded_file = st.file_uploader('Upload customer CSV',type=['csv'])
    if uploaded_file:
        batch_dataframe = pd.read_csv(uploaded_file)
        if st.button('🚀 •Run predictive analysis'):
            with st.spinner('AI analysis in progress...'):
                results = predictor.predict_probabilities(batch_dataframe)
                batch_dataframe['Churn probability (%)'] = (results*100).round(2)
                batch_dataframe['Status'] = batch_dataframe['Churn probability (%)'].apply(lambda x: '⚠️ High-risk customer' if x > 50 else '✅ Loyal customer')
                batch_dataframe = batch_dataframe.sort_values(by='Churn probability (%)',ascending=False)
                st.dataframe(batch_dataframe.style.background_gradient(subset=['Churn probability (%)'],cmap='Reds'))
                csv = batch_dataframe.to_csv(index=False).encode('utf-8')
                st.download_button(label='📥 •Download results (.csv)',data=csv,file_name='churn_results.csv',mime='text/csv')