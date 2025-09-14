"""
NetCDF file processing module with enhanced context for RAG
"""
import xarray as xr
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
import json


class NetCDFProcessor:
    """Process NetCDF files and extract metadata with enhanced context"""

    def __init__(self, data_path: Path):
        self.data_path = Path(data_path)

    def extract_metadata(self, file_path: Path) -> Dict[str, Any]:
        """Extract metadata from a single NetCDF file"""
        try:
            with xr.open_dataset(file_path) as ds:
                metadata = {
                    'filename': file_path.name,
                    'file_path': str(file_path),
                    'variables': list(ds.variables.keys()),
                    'dimensions': dict(ds.dims),
                    'global_attributes': dict(ds.attrs),
                    'variable_descriptions': {},
                    'coordinate_variables': [],
                    'data_variables': []
                }

                # Extract variable metadata
                for var in ds.variables:
                    var_attrs = dict(ds[var].attrs) if hasattr(ds[var], 'attrs') else {}
                    metadata['variable_descriptions'][var] = {
                        'attributes': var_attrs,
                        'dimensions': list(ds[var].dims),
                        'shape': ds[var].shape,
                        'dtype': str(ds[var].dtype)
                    }

                    # Categorize variables
                    if var in ds.coords:
                        metadata['coordinate_variables'].append(var)
                    else:
                        metadata['data_variables'].append(var)

                return metadata

        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return None

    def create_text_chunks(self, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Convert NetCDF metadata to searchable text chunks with enhanced context"""
        chunks = []

        if not metadata:
            return chunks

        # File overview chunk with enhanced context
        overview = self._create_overview_chunk(metadata)
        chunks.append(overview)

        # Global attributes chunk (separate from overview for better retrieval)
        global_attrs_chunk = self._create_global_attributes_chunk(metadata)
        chunks.append(global_attrs_chunk)

        # Dimensions chunk (separate for dimension-specific queries)
        dimensions_chunk = self._create_dimensions_chunk(metadata)
        chunks.append(dimensions_chunk)

        # Variable-specific chunks with enhanced context
        for var, var_info in metadata['variable_descriptions'].items():
            var_chunk = self._create_variable_chunk(metadata['filename'], var, var_info)
            chunks.append(var_chunk)

        return chunks

    def _create_overview_chunk(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Create enhanced file overview chunk"""
        content = f"NETCDF FILE OVERVIEW - {metadata['filename']}\n\n"
        
        # Add context about what this chunk contains
        content += "This chunk contains OVERVIEW INFORMATION about the NetCDF file structure.\n\n"
        
        content += f"Source File: {metadata['filename']}\n"
        content += f"Total Variables: {len(metadata['variables'])}\n"
        content += f"Data Variables ({len(metadata['data_variables'])}): {', '.join(metadata['data_variables'])}\n"
        content += f"Coordinate Variables ({len(metadata['coordinate_variables'])}): {', '.join(metadata['coordinate_variables'])}\n"
        content += f"Number of Dimensions: {len(metadata['dimensions'])}\n\n"
        
        # Add variable type classification
        content += "VARIABLE CLASSIFICATION:\n"
        oceanographic_vars = []
        metadata_vars = []
        
        for var in metadata['data_variables']:
            var_upper = var.upper()
            if any(term in var_upper for term in ['TEMP', 'PRES', 'PSAL', 'JULD', 'LAT', 'LON']):
                oceanographic_vars.append(var)
            else:
                metadata_vars.append(var)
        
        if oceanographic_vars:
            content += f"  Oceanographic Data: {', '.join(oceanographic_vars)}\n"
        if metadata_vars:
            content += f"  Metadata Variables: {', '.join(metadata_vars)}\n"

        return {
            'content': content,
            'metadata': {
                'source': metadata['filename'],
                'file_path': metadata['file_path'],
                'type': 'overview',
                'content_type': 'file_structure_overview',
                'variables': ', '.join(metadata['variables']),
                'data_variables': ', '.join(metadata['data_variables']),
                'coordinate_variables': ', '.join(metadata['coordinate_variables'])
            }
        }

    def _create_global_attributes_chunk(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Create dedicated global attributes chunk"""
        content = f"GLOBAL ATTRIBUTES - {metadata['filename']}\n\n"
        
        content += "This chunk contains GLOBAL ATTRIBUTES (file-level metadata) for the NetCDF file.\n\n"
        
        content += f"Source File: {metadata['filename']}\n\n"
        content += "GLOBAL ATTRIBUTES (File-level metadata):\n"
        
        for attr, value in metadata['global_attributes'].items():
            content += f"  {attr}: {value}\n"

        return {
            'content': content,
            'metadata': {
                'source': metadata['filename'],
                'file_path': metadata['file_path'],
                'type': 'global_attributes',
                'content_type': 'global_attributes_metadata',
                'attribute_count': str(len(metadata['global_attributes']))
            }
        }

    def _create_dimensions_chunk(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Create dedicated dimensions chunk"""
        content = f"DIMENSIONS INFORMATION - {metadata['filename']}\n\n"
        
        content += "This chunk contains DIMENSIONS information for the NetCDF file.\n\n"
        
        content += f"Source File: {metadata['filename']}\n\n"
        content += "FILE DIMENSIONS:\n"
        
        for dim_name, dim_size in metadata['dimensions'].items():
            content += f"  {dim_name}: {dim_size}\n"
        
        content += f"\nTotal Dimensions: {len(metadata['dimensions'])}\n"
        
        # Add dimension analysis
        content += "\nDIMENSION ANALYSIS:\n"
        if 'N_PROF' in metadata['dimensions']:
            content += f"  Number of Profiles: {metadata['dimensions']['N_PROF']}\n"
        if 'N_LEVELS' in metadata['dimensions']:
            content += f"  Number of Depth Levels: {metadata['dimensions']['N_LEVELS']}\n"

        return {
            'content': content,
            'metadata': {
                'source': metadata['filename'],
                'file_path': metadata['file_path'],
                'type': 'dimensions',
                'content_type': 'file_dimensions_structure',
                'dimension_count': str(len(metadata['dimensions'])),
                'dimensions': ', '.join(metadata['dimensions'].keys())
            }
        }

    def _create_variable_chunk(self, filename: str, var_name: str, var_info: Dict) -> Dict[str, Any]:
        """Create enhanced variable-specific chunk"""
        content = f"VARIABLE DETAILS - {var_name}\n"
        content += f"Source File: {filename}\n\n"
        
        # Add context about what this variable contains
        content += f"This chunk contains detailed information about the {var_name} variable.\n\n"
        
        content += f"Variable Name: {var_name}\n"
        content += f"Dimensions: {var_info['dimensions']}\n"  
        content += f"Shape: {var_info['shape']}\n"
        content += f"Data Type: {var_info['dtype']}\n\n"
        
        # Enhanced variable categorization
        var_category = self._categorize_variable(var_name)
        if var_category:
            content += f"VARIABLE CATEGORY: {var_category}\n\n"
        
        # Add variable attributes with enhanced context
        if var_info['attributes']:
            content += f"VARIABLE ATTRIBUTES for {var_name}:\n"
            for attr, value in var_info['attributes'].items():
                content += f"  {attr}: {value}\n"
        else:
            content += f"No attributes defined for variable {var_name}.\n"

        return {
            'content': content,
            'metadata': {
                'source': filename,
                'type': 'variable',
                'variable_name': var_name,
                'content_type': f'variable_details_{var_name.lower()}',
                'variable_category': var_category or 'other',
                'dimensions': ', '.join(var_info['dimensions']),
                'shape': str(var_info['shape']),
                'dtype': var_info['dtype']
            }
        }

    def _categorize_variable(self, var_name: str) -> str:
        """Categorize variables for better search context"""
        var_upper = var_name.upper()
        
        # Oceanographic measurements
        if 'TEMP' in var_upper:
            return 'Temperature measurement data'
        elif 'PRES' in var_upper:
            return 'Pressure measurement data'
        elif 'PSAL' in var_upper:
            return 'Salinity measurement data'
        elif var_upper in ['JULD', 'JULD_QC', 'JULD_LOCATION']:
            return 'Time/Date information'
        elif var_upper in ['LATITUDE', 'LONGITUDE']:
            return 'Geographic coordinates'
        elif var_upper in ['POSITION_QC', 'POSITIONING_SYSTEM']:
            return 'Position quality information'
        
        # Quality control variables
        elif '_QC' in var_upper:
            return 'Quality control flags'
        elif '_ADJUSTED' in var_upper:
            return 'Adjusted measurement data'
        elif '_ERROR' in var_upper:
            return 'Measurement error estimates'
        
        # Metadata variables
        elif var_upper in ['DATA_TYPE', 'FORMAT_VERSION', 'HANDBOOK_VERSION']:
            return 'File format metadata'
        elif var_upper in ['PLATFORM_NUMBER', 'FLOAT_SERIAL_NO', 'WMO_INST_TYPE']:
            return 'Instrument metadata'
        elif 'HISTORY' in var_upper:
            return 'Data processing history'
        elif 'SCIENTIFIC_CALIB' in var_upper:
            return 'Calibration information'
        
        return None

    def process_all_files(self) -> List[Dict[str, Any]]:
        """Process all NetCDF files in the data directory"""
        all_chunks = []
        nc_files = list(self.data_path.glob("*.nc"))

        print(f"Found {len(nc_files)} NetCDF files to process")

        for file_path in nc_files:
            print(f"Processing: {file_path.name}")
            metadata = self.extract_metadata(file_path)
            if metadata:
                chunks = self.create_text_chunks(metadata)
                all_chunks.extend(chunks)
                print(f"  Generated {len(chunks)} chunks for {file_path.name}")

        print(f"Generated {len(all_chunks)} total text chunks")
        return all_chunks

    def save_processed_data(self, chunks: List[Dict[str, Any]], output_path: Path):
        """Save processed chunks to JSON file"""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(chunks, f, indent=2, default=str)
        
        print(f"Saved processed data to {output_path}")
