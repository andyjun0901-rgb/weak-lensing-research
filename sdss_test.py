
from astroquery.sdss import SDSS

query = """
SELECT TOP 5
    objID,
    ra,
    dec
FROM PhotoObj
WHERE type = 3
"""

print("Testing SDSS DR20...")

response = SDSS.query_sql_async(
    query,
    data_release=20,
    timeout=120,
    cache=False
)

print("Request URL:", response.url)
print("Status Code:", response.status_code)
print("Content Type:", response.headers.get("Content-Type"))

print("\nServer Response:")
print(response.text[:3000])
