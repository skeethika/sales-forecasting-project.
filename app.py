# Future Revenue Prediction
st.header("Future Revenue Prediction")

selected_date = st.date_input("Select prediction date")

if st.button("Predict Revenue"):

    user_date = pd.to_datetime(selected_date)

    last_date = monthly_data["month"].max().to_timestamp()

    if user_date.to_period("M") <= last_date.to_period("M"):

        st.warning("Select a month after December 2025.")

    else:

        time_index = (
            len(monthly_data)
            + (user_date.year - last_date.year) * 12
            + (user_date.month - last_date.month)
            - 1
        )

        month_sin = __import__('math').sin(
            2 * 3.141592653589793 * user_date.month / 12
        )

        month_cos = __import__('math').cos(
            2 * 3.141592653589793 * user_date.month / 12
        )

        input_data = pd.DataFrame({
            "time_index": [time_index],
            "month_sin": [month_sin],
            "month_cos": [month_cos]
        })

        prediction = model.predict(input_data)[0]

        st.success("Revenue Prediction Completed!")

        st.metric(
            "Predicted Revenue",
            f"₹ {prediction:,.2f}"
        )

model = joblib.load("sales_forecasting_model.pkl")



    
    
