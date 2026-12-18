# Hotel Cancellation Predictor:
This is a data-science project which helps in predicting whether the customer cancels out a hotel booking before they have arrived at the hotel.

# Problem:
Can we predict whether a customer(s) will cancel a hotel booking based on their past/present data that we have as a hotel?

# Explanation of features:
`lead_time`: Number of days that elapsed between the date of booking and the arrival date.<br>
`stays_in_week/weekend_nights`: Number of weekend/week nights the guest booked to stay at the hotel.<br>
`previous_cancellations`: Number of previous bookings that we cancelled by the customer prior to current booking.<br>
`booking_changes`: Number of changes/amendments made to the booking.<br>
`adr`: Average Daily Rate as defined by dividing the sum of all lodging transactions by the total number of staying nights.<br>
`total_of_special_requests`: Number of special requests made by the customer (e.g. twin bed or high floor).

More self-explanatory features are explained further on: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand.

# Conclusion:
Thus, a model of ~86% accuracy was trained to predict the hotel booking cancellations after thorough exploratory data analysis, preprocessing as well as hyperparameter training.

# Applications:
1. **Staff management**: Forecast can help in managing the number employees for housekeeping, food services, etc along with their shifts.
2. **Room planning**: Forecast can help estimating the number of rooms that are likely to remain occupied/vacant which help prepare for emergency bookings.
3. **Inventory planning**: Prediction can help deciding over what resources are urgently needed to be bought since one can have a good idea of how many people might be staying at the hotel and in what rooms.
4. **Revenue management**: Overbooking can cause to lower stars and overall loss through refunds which is prevented with this predictor.
5. **Targeted reminders**: Timely reminders can be sent to customers that are likely to cancel the bookings or whose prediction is uncertain for confirmation or modification of the room bookings.

# The Project Structure:
```
project/
|-- data/
|   |--README.md
|-- src/
|   |-- config.py
|   |-- load.py
|   |-- main.py
|   |-- model.py
|   └-- preprocessing.py
|-- notebook/
|   └-- main.ipynb (WIP)
|-- LICENSE
|-- requirements.txt
└-- README.md
```

# TODOs:
- [x] Finish the modular code(src/*).
- [x] Make a clear writeup in the notebook.
- [x] Add applications in the core README.
