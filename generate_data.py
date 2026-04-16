import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

np.random.seed(42)
random.seed(42)

cities = ["Karachi", "Lahore", "Islamabad", "Peshawar", "Multan"]
departments = ["General", "Cardiology", "Ortho", "Dermatology", "Pediatrics"]
seniority_levels = ["Junior", "Mid", "Senior"]

city_clinics = []
for city in cities:
    n = random.randint(3, 4)
    for i in range(1, n + 1):
        city_clinics.append((city, f"{city[:3].upper()}-Clinic-{i}"))

clinics_df = pd.DataFrame(city_clinics, columns=["city", "clinic_name"])
clinics_df["clinic_id"] = range(1, len(clinics_df) + 1)

doctor_names = [
    "Dr. Ahmed", "Dr. Sara", "Dr. Bilal", "Dr. Ayesha", "Dr. Hassan",
    "Dr. Hira", "Dr. Usman", "Dr. Fatima", "Dr. Ali", "Dr. Maryam",
    "Dr. Zain", "Dr. Noor", "Dr. Hamza", "Dr. Iqra", "Dr. Danish",
    "Dr. Kiran", "Dr. Fahad", "Dr. Nimra", "Dr. Saad", "Dr. Rabia"
]

doctors = []
doctor_id = 1

for _, clinic in clinics_df.iterrows():
    for dept in departments:
        n_docs = random.randint(2, 3)
        for _ in range(n_docs):
            seniority = random.choices(
                seniority_levels, weights=[0.35, 0.40, 0.25], k=1
            )[0]

            base_fee = {
                "General": 1500,
                "Cardiology": 3000,
                "Ortho": 2500,
                "Dermatology": 2200,
                "Pediatrics": 1800
            }[dept]

            seniority_multiplier = {
                "Junior": 1.0,
                "Mid": 1.2,
                "Senior": 1.5
            }[seniority]

            doctors.append({
                "doctor_id": doctor_id,
                "doctor_name": random.choice(doctor_names) + f" {doctor_id}",
                "city": clinic["city"],
                "clinic_id": clinic["clinic_id"],
                "clinic_name": clinic["clinic_name"],
                "department": dept,
                "seniority": seniority,
                "consultation_fee": int(base_fee * seniority_multiplier)
            })
            doctor_id += 1

doctors_df = pd.DataFrame(doctors)

n_patients = 2500
patients = []
for pid in range(1, n_patients + 1):
    patients.append({
        "patient_id": pid,
        "is_returning": random.choices([0, 1], weights=[0.45, 0.55], k=1)[0]
    })

patients_df = pd.DataFrame(patients)

start_date = datetime(2024, 1, 1)
end_date = datetime(2024, 12, 31)
days = (end_date - start_date).days + 1

appointments = []
appointment_id = 1

for _ in range(12000):
    doctor = doctors_df.sample(1).iloc[0]
    patient = patients_df.sample(1).iloc[0]

    appt_date = start_date + timedelta(days=random.randint(0, days - 1))
    appt_hour = random.choice([9, 10, 11, 12, 14, 15, 16, 17, 18])
    weekday = appt_date.strftime("%A")
    month = appt_date.strftime("%Y-%m")

    no_show_prob = 0.08

    if appt_hour >= 17:
        no_show_prob += 0.07
    if doctor["department"] in ["Dermatology", "General"]:
        no_show_prob += 0.03
    if weekday in ["Saturday", "Sunday"]:
        no_show_prob += 0.05
    if patient["is_returning"] == 0:
        no_show_prob += 0.08

    cancel_prob = 0.07
    completed_prob = max(0.0, 1 - (no_show_prob + cancel_prob))

    status = random.choices(
        ["completed", "cancelled", "no-show"],
        weights=[completed_prob, cancel_prob, no_show_prob],
        k=1
    )[0]

    revenue = doctor["consultation_fee"] if status == "completed" else 0

    appointments.append({
        "appointment_id": appointment_id,
        "patient_id": patient["patient_id"],
        "doctor_id": doctor["doctor_id"],
        "doctor_name": doctor["doctor_name"],
        "city": doctor["city"],
        "clinic_name": doctor["clinic_name"],
        "department": doctor["department"],
        "seniority": doctor["seniority"],
        "consultation_fee": doctor["consultation_fee"],
        "appointment_date": appt_date.date(),
        "month": month,
        "weekday": weekday,
        "appointment_hour": appt_hour,
        "is_returning": patient["is_returning"],
        "status": status,
        "revenue": revenue,
        "is_no_show": 1 if status == "no-show" else 0
    })
    appointment_id += 1

appointments_df = pd.DataFrame(appointments)
appointments_df.to_csv("meditrack_appointments.csv", index=False)

print("Generated meditrack_appointments.csv successfully.")
print(appointments_df.head())
