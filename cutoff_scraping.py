"""
TNEA Website Scraper
Extracts cutoff data from https://tnea.kanna.in/search
"""

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
import pandas as pd
import time
import json

class TNEAScraper:
    def __init__(self, headless=True):
        """Initialize the scraper with Selenium WebDriver"""
        chrome_options = Options()
        if headless:
            chrome_options.add_argument('--headless')
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-blink-features=AutomationControlled')
        chrome_options.add_experimental_option('excludeSwitches', ['enable-automation'])
        
        self.driver = webdriver.Chrome(options=chrome_options)
        self.base_url = 'https://tnea.kanna.in/search'  # Updated to /search based on HTML
        self.data = []
    
    def scrape_cutoffs(self):
        """Scrape cutoff data for all categories from the DataTable, handling pagination"""
        print("Scraping cutoff data for all categories...")
        
        try:
            # Navigate to the website
            self.driver.get(self.base_url)
            
            # Wait for the DataTable to load
            wait = WebDriverWait(self.driver, 20)
            wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, '#colleges_table tbody tr')))
            
            while True:
                # Scroll to ensure all content is loaded
                self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                time.sleep(2)  # Wait for content to stabilize
                
                # Find all rows in the current page
                rows = self.driver.find_elements(By.CSS_SELECTOR, '#colleges_table tbody tr')
                if not rows:
                    print("No rows found in the table.")
                    break
                
                for row in rows:
                    cols = row.find_elements(By.TAG_NAME, 'td')
                    if len(cols) >= 8:  # Ensure all expected columns are present
                        entry = {
                            'college_name': cols[6].text.strip(),  # College Name
                            'department': cols[5].text.strip(),    # Department
                            'counselling_code': cols[7].text.strip(),  # Counselling Code
                            'cutoffs': {
                                'BC': cols[0].text.strip(),  # BC Cutoff
                                'OC': cols[1].text.strip(),  # OC Cutoff
                                'MBC': cols[2].text.strip(), # MBC Cutoff
                                'SC': cols[3].text.strip(),  # SC Cutoff
                                'ST': cols[4].text.strip()   # ST Cutoff
                            },
                            'year': 2024
                        }
                        self.data.append(entry)
                
                print(f"Scraped {len(rows)} entries from current page. Total so far: {len(self.data)}")
                
                # Check for the "Next" button and click it if enabled
                try:
                    next_button = wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, '.dataTables_paginate .next')))
                    if 'disabled' in next_button.get_attribute('class') or next_button.get_attribute('aria-disabled') == 'true':
                        print("No more pages to scrape.")
                        break
                    next_button.click()
                    time.sleep(3)  # Wait for the next page to load
                    wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, '#colleges_table tbody tr')))
                except:
                    print("No more pages or 'Next' button not found.")
                    break
            
            print(f"Total entries scraped: {len(self.data)}")
            
        except Exception as e:
            print(f"Error scraping data: {str(e)}")
            # Save screenshot for debugging
            self.driver.save_screenshot('debug_error.png')
            # Log page source for further inspection
            with open('debug_page_source.html', 'w', encoding='utf-8') as f:
                f.write(self.driver.page_source)
    
    def scrape_all_categories(self):
        """Scrape data for all categories (single call since all are in one table)"""
        self.scrape_cutoffs()
    
    def merge_categories(self):
        """Return data as is, since cutoffs are already merged per row"""
        return self.data
    
    def save_to_json(self, filename='tnea_raw_data.json'):
        """Save raw scraped data to JSON"""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
        print(f"Raw data saved to {filename}")
    
    def save_merged_to_json(self, filename='tnea_merged_data.json'):
        """Save merged data to JSON"""
        merged = self.merge_categories()
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(merged, f, indent=2, ensure_ascii=False)
        print(f"Merged data saved to {filename}")
        return merged
    
    def close(self):
        """Close the browser"""
        self.driver.quit()

# Alternative: Beautiful Soup approach (if data is in static HTML)
def scrape_with_requests():
    """
    Alternative scraper using requests + BeautifulSoup
    Use this if the data is available in static HTML
    """
    import requests
    from bs4 import BeautifulSoup
    
    url = 'https://tnea.kanna.in/search'
    response = requests.get(url)
    soup = BeautifulSoup(response.content, 'html.parser')
    
    # Find the table
    table = soup.find('table', id='colleges_table')
    data = []
    if table:
        rows = table.find('tbody').find_all('tr')
        for row in rows:
            cols = row.find_all('td')
            if len(cols) >= 8:
                data.append({
                    'college_name': cols[6].text.strip(),
                    'department': cols[5].text.strip(),
                    'counselling_code': cols[7].text.strip(),
                    'cutoffs': {
                        'BC': cols[0].text.strip(),
                        'OC': cols[1].text.strip(),
                        'MBC': cols[2].text.strip(),
                        'SC': cols[3].text.strip(),
                        'ST': cols[4].text.strip()
                    },
                    'year': 2024
                })
    
    return data

# Main execution
if __name__ == "__main__":
    print("Starting TNEA data scraping...")
    
    scraper = TNEAScraper(headless=False)  # Set to True for headless mode
    
    try:
        # Scrape all categories
        scraper.scrape_all_categories()
        
        # Save raw data
        scraper.save_to_json()
        
        # Merge and save
        merged_data = scraper.save_merged_to_json()
        
        print(f"\nTotal entries scraped: {len(scraper.data)}")
        print(f"Total unique programs: {len(merged_data)}")
        
    finally:
        scraper.close()
    
    print("\nScraping complete!")