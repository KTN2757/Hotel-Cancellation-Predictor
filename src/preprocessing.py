from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

num_cols = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "adr",
    "total_of_special_requests",
]
cat_cols = [
    "arrival_date_month",
    "hotel",
    "meal",
    "market_segment",
    "distribution_channel",
    "is_repeated_guest",
    "reserved_room_type",
    "assigned_room_type",
]


def build_preprocessor():
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = OneHotEncoder(handle_unknown="ignore")

    transformer = ColumnTransformer(
        [
            ("numeric", numeric, num_cols),
            ("categorical", categorical, cat_cols),
        ],
        n_jobs=-1,
    )
    return transformer


def split_data(df, features, target, random_state=0):
    X = df[features]
    Y = df[target]

    X_trainvalid, X_test, Y_trainvalid, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=random_state, stratify=Y
    )
    X_train, X_valid, Y_train, Y_valid = train_test_split(
        X_trainvalid,
        Y_trainvalid,
        test_size=0.25,
        random_state=random_state,
        stratify=Y_trainvalid,
    )

    return {
        "X_train": X_train,
        "X_valid": X_valid,
        "X_test": X_test,
        "Y_train": Y_train,
        "Y_valid": Y_valid,
        "Y_test": Y_test,
    }
