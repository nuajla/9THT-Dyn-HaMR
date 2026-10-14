import pandas as pd

input_file = "Exam-2026-07-10.csv"
output_file = "healthy_patients.csv"

df = pd.read_csv(input_file)

# Odstrani vse paciente, kjer je patient == 1
df = df[df["patient"] != 1]

df.to_csv(output_file, index=False)

print(f"Končano. Shranjeno v: {output_file}")
print(f"Preostalo vrstic: {len(df)}")