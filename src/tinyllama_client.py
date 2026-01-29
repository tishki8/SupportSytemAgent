import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import logging

class TinyLlamaClient:
    """
    Wrapper class for TinyLlama model to handle text classification and rewriting.
    Uses local CPU inference only.
    """
    
    def __init__(self, model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
        """
        Initialize TinyLlama model and tokenizer.
        
        Args:
            model_name: Hugging Face model identifier
        """
        self.model_name = model_name
        self.device = "cpu"
        self.tokenizer = None
        self.model = None
        self.logger = logging.getLogger(__name__)
        
    def load_model(self):
        """Load model and tokenizer into memory."""
        try:
            self.logger.info(f"Loading TinyLlama model: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                device_map="cpu",
                low_cpu_mem_usage=True
            )
            
            # Set padding token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            self.logger.info("Model loaded successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            return False
    
    def classify_text(self, text, categories):
        """
        Classify text into one of the provided categories.
        
        Args:
            text (str): Input text to classify
            categories (list): List of category strings
            
        Returns:
            str: Predicted category
        """
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Create classification prompt
        categories_str = ", ".join(categories)
        prompt = f"""Classify the following support ticket into one of these categories: {categories_str}

Ticket: "{text}"

Category:"""
        
        try:
            inputs = self.tokenizer.encode(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = inputs.to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_new_tokens=10,
                    num_return_sequences=1,
                    temperature=0.1,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract the category from the response
            predicted_category = response.split("Category:")[-1].strip().split()[0]
            
            # Validate the prediction is one of the categories
            if predicted_category in categories:
                return predicted_category
            else:
                # Fallback to first category if prediction is invalid
                return categories[0]
                
        except Exception as e:
            self.logger.error(f"Classification failed: {e}")
            return categories[0]  # Fallback
    
    def detect_urgency(self, text):
        """
        Detect urgency level (Low/High) from text.
        
        Args:
            text (str): Input text to analyze
            
        Returns:
            str: "High" or "Low"
        """
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        prompt = f"""Analyze the urgency of this support ticket. Respond with only "High" or "Low".

Ticket: "{text}"

Urgency:"""
        
        try:
            inputs = self.tokenizer.encode(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = inputs.to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_new_tokens=5,
                    num_return_sequences=1,
                    temperature=0.1,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            urgency = response.split("Urgency:")[-1].strip().split()[0]
            
            # Normalize response
            if urgency.lower() in ["high", "urgent", "critical"]:
                return "High"
            else:
                return "Low"
                
        except Exception as e:
            self.logger.error(f"Urgency detection failed: {e}")
            return "Low"  # Default fallback
    
    def rewrite_response(self, original_solution, new_context):
        """
        Rewrite a solution to fit a new context.
        
        Args:
            original_solution (str): The original solution text
            new_context (str): The new ticket context
            
        Returns:
            str: Rewritten response
        """
        if not self.model or not self.tokenizer:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        prompt = f"""Rewrite the following solution to address the new customer ticket context. Make it professional and helpful.

Original Solution: "{original_solution}"

New Ticket Context: "{new_context}"

Rewritten Response:"""
        
        try:
            inputs = self.tokenizer.encode(prompt, return_tensors="pt", truncation=True, max_length=512)
            inputs = inputs.to(self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_new_tokens=150,
                    num_return_sequences=1,
                    temperature=0.3,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            rewritten = response.split("Rewritten Response:")[-1].strip()
            
            return rewritten if rewritten else original_solution
            
        except Exception as e:
            self.logger.error(f"Response rewriting failed: {e}")
            return original_solution  # Fallback
    
    def unload_model(self):
        """Unload model from memory to free resources."""
        if self.model:
            del self.model
            self.model = None
        if self.tokenizer:
            del self.tokenizer
            self.tokenizer = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self.logger.info("Model unloaded from memory")
