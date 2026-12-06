
import re
import csv

sql_file = r"C:\Users\HF\Downloads\TAWOS.sql\TAWOS.sql"
output_file = r"C:\tawos_export\sprints.csv"

print("Reading TAWOS SQL dump...")

columns = [
    "Sprint_ID",
    "JiraID",
    "Name",
    "Sprint_State",
    "Start_Date",
    "End_Date",
    "Activated_Date",
    "Complete_Date",
    "Project_ID"
]

count = 0

with open(sql_file, "r", encoding="utf-8", errors="replace") as f, \
     open(output_file, "w", newline="", encoding="utf-8") as out:

    writer = csv.writer(out)
    writer.writerow(columns)

    for line in f:
        if not line.startswith("INSERT INTO `Sprint` VALUES"):
            continue

        # Extract each sprint record from the INSERT statement
        records = re.findall(r"\((.*?)\)(?:,|;)", line)

        for record in records:
            values = re.findall(
                r"'((?:[^'\\]|\\.)*)'|([^,]+)",
                record
            )

            row = []
            for quoted, unquoted in values:
                value = quoted if quoted else unquoted.strip()

                if value == "NULL":
                    value = ""

                row.append(value)

            if len(row) == 9:
                writer.writerow(row)
                count += 1

print("\nExtraction completed!")
print("Total sprint records:", count)
print("Saved to:", output_file)
