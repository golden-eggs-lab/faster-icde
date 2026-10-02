class NumericSemanticType:
	def __init__(self):
		self.description: str = '' # short sentence representing the canonical characteristics of this SemanticType
		self.valid_range: list = [] # two-length list representing the lower and upper bound of this SemanticType. If either bound is open, use float('inf')
		self.dtype: object = None # primitive data-type associated with the type (float, int, etc.)
		self.format: str = '' # short sentence that describes the canonical format of this semantic type
		self.examples: list = [] # 5-length list with 5 examples of the canonical format of this SemanticType, stored as floats
	def cast(self, val): # Cast value to the canonical format
		pass
class NumericSemanticTypeWithUnits(NumericSemanticType):
	def __init__(self):
		self.description: str = '' # short sentence representing the canonical characteristics of this SemanticType
		self.valid_range: list = [] # two-length list representing the lower and upper bound of this SemanticType. If either bound is open, use float('inf')
		self.dtype: object = None # primitive data-type associated with the type (float, int, etc.)
		self.format: str = '' # short sentence that describes the canonical format of this semantic type
		self.unit: str = '' # short sentence that describes the units and why it was selected
		self.examples: list = [] # 5-length list with 5 examples of the canonical format of this SemanticType, stored as floats
	def cast(self, val): # Cast value to the canonical format
		pass
class CategoricalSemanticType:
	def __init__(self):
		self.description: str = '' # short sentence representing the canonical characteristics of this SemanticType
		self.valid_values: str = '' # short sentence describing the domain of values that this Categorical variable should take
		self.format: str = '' # short sentence that describes the canonical format of this semantic type
		self.examples: list = [] # 5-length list with 5 examples of the canonical format of this SemanticType, stored as strings
	def cast(self, val): # Cast value from to the canonical format
		pass
class CategoricalEnumSemanticType(CategoricalSemanticType):
	def __init__(self):
		self.description: str = '' # short sentence representing the canonical characteristics of this SemanticType
		self.valid_values: str = '' # short sentence describing the finite domain of values that this Categorical variable should take
		self.format: str = '' # short sentence that describes the canonical format of this semantic type
		self.examples: list = [] # 5-length list with 5 examples of the canonical format of this SemanticType, stored as strings
	def cast(self, val): # Cast value to the canonical format
		pass
class BooleanSemanticType:
	def __init__(self):
		self.valid_values: list = [] # 2-len list of valid values
	def cast(self, val): # Cast value from column to a value defined in self.valid_values
		pass
class GeneralSemanticType:
	def __init__(self):
		self.description: str = '' # Short string description of what the Type Represents
		self.format: str = '' # Short string description of a single, canonical representation that spans the inputs
		self.examples: list = [] # 5-length list with 5 examples of the canonical format of this SemanticType, stored as floats
	def super_cast(self, val): # From any class, convert the expected output of its cast() method, to the format described in self.format
		pass
	def validate(self, val): # Generate validation code that performs sanity-checks on the casted data, i.e. range checking, comparison to average value, etc.
		casted_val = self.super_cast(val)
		pass
