
from astroquery.sdss import SDSS

query = """
SELECT TOP 5
    fieldID,
    psfWidth_r
FROM Field
"""

response = SDSS.query_sql_async(
    query,
    data_release=19,
    timeout=120,
    cache=False
)

print("Status Code:", response.status_code)
print(response.text[:5000])
