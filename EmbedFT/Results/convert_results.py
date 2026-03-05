import re
import pandas as pd

def parse_results(filename):
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    data = []
    for line in lines:
        if not line.strip():  # Skip empty lines
            continue
            
        # Extract epoch number
        epoch_match = re.search(r'Epoch (\d+)/50', line)
        if epoch_match:
            epoch = int(epoch_match.group(1))
            
            # Extract all metrics
            metrics = re.findall(r'([A-Za-z0-9]+): ([\d.]+)', line)
            
            # Create dictionary for this epoch
            epoch_data = {'Epoch': epoch}
            for metric, value in metrics:
                epoch_data[metric] = float(value)
            
            data.append(epoch_data)
    
    return pd.DataFrame(data)

# Convert results.txt to CSV
df = parse_results('results.txt')
df.to_csv('results.csv', index=False)
print("Conversion complete! Created results.csv")
