from bs4 import BeautifulSoup
import requests
import pandas as pd

url = 'https://en.wikipedia.org/wiki/List_of_largest_companies_by_revenue'

print("Fetching data from Wikipedia...")
page = requests.get(url)
soup = BeautifulSoup(page.content, 'html.parser')

# Find the table with a simpler, more reliable selector
table = soup.find('table', {'class': 'wikitable'})

if table:
    print("Table found! Extracting data...")
    
    # Extract headers
    headers = []
    header_row = table.find('tr')
    if header_row:
        for th in header_row.find_all(['th', 'td']):
            text = th.get_text().strip()
            if text:  # Only add non-empty headers
                headers.append(text)
    
    print(f"Found {len(headers)} headers: {headers}")
    print("-" * 80)
    
    # Extract data rows
    rows = []
    for i, tr in enumerate(table.find_all('tr')[1:50]):  # Get first 10 rows after header
        row = []
        for td in tr.find_all(['td', 'th']):
            text = td.get_text().strip()
            row.append(text)
        
        if row:  # Only add non-empty rows
            print(f"Row {i+1} has {len(row)} columns: {row[:9]}..." if len(row) > 3 else f"Row {i+1} has {len(row)} columns: {row}")
            rows.append(row)
    
    print(f"\nExtracted {len(rows)} rows of data")
    print("-" * 80)
    
    # Validate data structure before creating DataFrame
    if rows:
        # Find the most common row length
        row_lengths = [len(row) for row in rows]
        max_cols = max(row_lengths)
        
        print(f"Row lengths: {row_lengths}")
        print(f"Maximum columns: {max_cols}")
        print(f"Headers count: {len(headers)}")
        
        # Pad headers if needed
        while len(headers) < max_cols:
            headers.append(f"Column_{len(headers)+1}")
        
        # Pad rows to match max_cols
        for row in rows:
            while len(row) < max_cols:
                row.append("")
        
        # Use only the number of headers that match our data
        final_headers = headers[:max_cols]
        
        print(f"Final headers ({len(final_headers)}): {final_headers}")
        
        # Display data in a formatted way
        for i, row in enumerate(rows[:50]):  # Show first 50 rows
            print(f"\nRow {i+1}:")
            for j, cell in enumerate(row):
                if j < len(final_headers):
                    print(f"  {final_headers[j]}: {cell}")
        
        # Create DataFrame
        try:
            df = pd.DataFrame(rows, columns=final_headers)
            print(f"\nDataFrame created successfully with shape: {df.shape}")
            print("\nFirst few rows:")
            print(df.head().to_string(index=False, max_colwidth=30))
            
            # Save to CSV
            df.to_csv('scraped_companies.csv', index=False)
            print(f"\nData saved to 'scraped_companies.csv'")
            
        except Exception as e:
            print(f"Error creating DataFrame: {e}")
            print("Saving raw data to text file instead...")
            with open('scraped_data.txt', 'w', encoding='utf-8') as f:
                f.write(f"Headers: {final_headers}\n\n")
                for i, row in enumerate(rows):
                    f.write(f"Row {i+1}: {row}\n")
            print("Raw data saved to 'scraped_data.txt'")
    
else:
    print("Table not found! Let's see what tables are available:")
    tables = soup.find_all('table')
    print(f"Found {len(tables)} tables on the page")
    
    for i, tbl in enumerate(tables[:50]):  # Show first 50 tables
        print(f"\nTable {i+1} classes: {tbl.get('class', 'No class')}")
        first_row = tbl.find('tr')
        if first_row:
            headers = [th.get_text().strip() for th in first_row.find_all(['th', 'td'])]
            print(f"Headers: {headers[:9]}...")  # Show first 9 headers


    


