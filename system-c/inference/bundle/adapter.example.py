"""Interface to be implemented by the ML member, not a new model."""
def load_model(artifact, contract):
    raise NotImplementedError('Load the approved artifact and its existing preprocessor')

def build_features(context, contract):
    raise NotImplementedError('Map only approved observations with exact training semantics')

def predict_ms(model, ordered_features, contract):
    raise NotImplementedError('Execute the existing model and return its target in milliseconds')
