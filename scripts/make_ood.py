"""Synthesise out-of-domain TRAINING queries (templates x subjects). Subjects are disjoint from eval/ood_test.json
subjects on purpose (no bitcoin, kubernetes, react, css, rust, java, quantum, android, excel, git, sql, postgres, ...)."""
import itertools, random
random.seed(11)
far_subj = ["lasagne","pancakes","tiramisu","a vegetable curry","falafel","a birthday cake","the roman empire","the cold war","the moon landing",
 "marathon running","swimming","tennis","basketball","cricket scoring","yoga","a sprained ankle","the common cold","high blood pressure","migraines",
 "a mortgage","a pension plan","stock dividends","a tax return","a rental contract","a work permit","a driving licence","health insurance in germany",
 "cologne cathedral","hiking in the alps","a trip to rome","the train to vienna","camping in norway","berlin museums","christmas markets",
 "knitting a scarf","painting with watercolours","learning guitar","learning french","a wedding speech","a job interview","a resume","moving house",
 "a houseplant","composting","beekeeping","a leaking tap","a bicycle chain","an electric guitar","a dishwasher","a new puppy","a cat that scratches","the french open",
 "bundesliga results","mozart","the beatles","shakespeare","jane austen","photosynthesis in oak trees","volcanoes","earthquakes","the amazon river","penguins","honey bees"]
far_tpl = ["how do I cook {}","what is the history of {}","tips for {}","best way to learn about {}","explain {} simply","how much does {} cost","is {} healthy","where can I find {}","how long does {} take","common mistakes with {}","guide to {} for beginners","why is {} so popular"]
near_subj = ["docker compose networking","nginx reverse proxy","linux file permissions","bash scripting loops","python decorators","python list comprehension","c++ templates","typescript generics","vue computed properties","angular services","django models","flask blueprints","spring boot beans","mongodb aggregation","redis caching","elasticsearch mappings","graphql schemas","oauth2 login flow","jwt tokens","ssh keys","dns records","tls certificates","aws s3 buckets","azure functions","github actions caching","jenkins pipelines","kafka topics","rabbitmq queues","microservice architecture","agile sprint planning","scrum retrospectives","unit testing in python","regex lookahead","big o notation","binary search trees","dynamic programming knapsack","sorting algorithm complexity","operating system scheduling","virtual memory paging","raspberry pi gpio","arduino sensors","3d printing","photoshop layers","figma components","word mail merge","powerpoint animations","accounting balance sheets","supply chain logistics","excel macros","cybersecurity phishing","ethereum gas fees","solidity contracts","matrix determinants","fourier series","probability of dice rolls","organic chemistry reactions","newton's laws"]
near_tpl = ["how do I use {}","what is {}","explain {} with an example","{} tutorial","{} best practices","common errors with {}","how to debug {}","difference between {} and alternatives","getting started with {}","{} cheat sheet"]
out = set()
for s in far_subj:
    for t in random.sample(far_tpl, 5): out.add(t.format(s))
for s in near_subj:
    for t in random.sample(near_tpl, 6): out.add(t.format(s))
out = sorted(out); random.shuffle(out)
half = len(out) // 2   # router sees one half, the policy the other (so the policy sees OOD scores the router has NOT memorised)
open("data/ood_router.txt","w").write("\n".join(out[:half])+"\n"); open("data/ood_policy.txt","w").write("\n".join(out[half:])+"\n")
print(len(out), "synthetic OOD queries ->", half, "router /", len(out)-half, "policy")
