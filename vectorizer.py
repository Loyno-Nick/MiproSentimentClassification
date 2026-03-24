from sklearn.feature_extraction.text import HashingVectorizer
import re
import os
import pickle
cur_dir = os.path.dirname(__file__)
# Look for pkl_objects in multiple locations
stop_path_candidates = [
    os.path.join(cur_dir, 'pkl_objects', 'stopwords.pkl'),
    os.path.join(cur_dir, '..', 'movieclassifier', 'pkl_objects', 'stopwords.pkl')
]
stop_path = next((p for p in stop_path_candidates if os.path.exists(os.path.abspath(p))), None)
if stop_path is None:
    raise FileNotFoundError('stopwords.pkl not found in expected locations')
stop = pickle.load(open(os.path.abspath(stop_path), 'rb'))
def tokenizer(text):
 text = re.sub('<[^>]*>', '', text)
 emoticons = re.findall('(?::|;|=)(?:-)?(?:\)|\(|D|P)',
 text.lower())
 text = re.sub('[\W]+', ' ', text.lower()) \
 + ' '.join(emoticons).replace('-', '')
 tokenized = [w for w in text.split() if w not in stop]
 return tokenized

vect = HashingVectorizer(decode_error='ignore',
 n_features=2**21,
 preprocessor=None,
 tokenizer=tokenizer)