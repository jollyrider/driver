import numpy as np
def get_ngarm(sentence,n):
    ngrams=[]
    word =sentence.split()
    for i in range(len(word)-n+1):
        ngram= ' '.join(word[i:i+n])
        ngrams.append(ngram)
    return ngrams
sentences = ["the cat sat", "the dog ran", "cat and dog", "the cat ran"]
n=2
num_hash=2
threshold = 0.9
all_shingles=[]
mod =5
for sent in sentences:
    shingle = get_ngarm(sent, n)
    for shing in shingle:
        all_shingles.append(shing)
shing_doc = np.zeros((len(all_shingles),len(sentences)))
for j,sent in enumerate(sentences):
    shingle = get_ngarm(sent, n)
    for shin in shingle:
        i = all_shingles.index(shin)
        shing_doc[i][j] = 1
#signature mat
def hashh(num_hash,mod):

    h1 = lambda r: (r+1)%mod
    h2 = lambda r:(3*r+1)%mod
    return [h1,h2]

signature = np.ones((num_hash,len(sentences)))*np.inf
for r in range(len(all_shingles)):
    h = hashh(num_hash,mod)
    h_v =[]
    for has in h:
        h_v.append(has(r))
    for c in range (len(sentences)):
        if(shing_doc[r][c]==1):
            for i in range(num_hash):
                signature[i][c] = min(signature[i][c], h_v[i])
print(signature)

#jaccard
def min_sim(v1,v2):
    tot=0
    for i in range(len(v1)):
        if(v1[i]==v2[i]):
            tot+=1
    return tot/len(v1)
#pairwise sim
for i in range(len(sentences)):
    print("\n")
    for j in range(len(sentences)):
        if(i==j):
            print("*",end="\t")
        elif(i<j):
            print(min_sim(signature[:,i], signature[:,j]),end="\t")
        else:
            print("-",end="\t")
#dupl det
for i in range(len(sentences)):
    for j in range(i+1,len(sentences)):
        if(min_sim(signature[:,i], signature[:,j])>threshold):
            print("docs ",i," ",j," are duplicates")
        
        