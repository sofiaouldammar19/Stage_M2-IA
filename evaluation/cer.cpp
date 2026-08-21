###
# Calcul du CER (Concept Error Rate) par distance de Levenshtein sur séquences
# de concepts BIO, pour deux formats de fichiers de prédictions :
#   - cam  : un seul fichier ref_label|pred_label (format CamemBERT augmenté)
#   - llama: deux fichiers séparés token|label (format LLM fine-tuné)
###

#include <WordDAG.h>
#include <WordDAGAlign.h>
#include <misc.h>
#include <math.h>

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <assert.h>

enum { REF, HYP };
enum { C, S, I, D };

struct Seg {
  WordDAG dag[2];
  WordDAG cdag[2];
  std::vector<int> annot_type[2];
  std::vector<int> astart[2], aend[2];
  std::vector<int> apstart, apend;
  std::vector<int> r2h, h2r;
  std::vector<WordDAGAlign::AlignSlot> alg;
};

static std::vector<Seg> segs;

static void load_segs(const char *fname, int slot, Vocabulary *voc, Vocabulary *cvoc)
{
  UnicodeString s = file_load_convert(fname, "iso-8859-1");
  file_reader *fr;
  Seg *seg = NULL;
  bool in_annot = false;
  int wid = 0;
  int cid = 0;
  int cline = 0;
  int segid = 0;
  for(fr = file_reader::multicol_closed(s, 2, 2, file_reader::COMMENTS_NONE); !fr->done(); fr->next()) {
    UnicodeString word = fr->col[0];
    UnicodeString type = fr->col[1];

    if(cline+1 != fr->get_line()) {
      if(in_annot) {
	seg->aend[slot].push_back(wid);
	in_annot = false;
      }
      if(segid == int(segs.size()))
	 segs.resize(segs.size() + 1);
      seg = &segs[segid++];
      wid = 0;
      cid = 0;
    }

    cline = fr->get_line();

    char mode;
    int tid = -1;
    if(type == "null" || type == "O")
      mode = 'O';
    else {
      if(type[1] == '-' && (type[0] == 'B' || type[0] == 'I')) {
	mode = type[0];
	tid = cvoc->get(UnicodeString(type, 2, type.length()-2));
      } else {
	mode = type[type.length()-1];
	tid = cvoc->get(UnicodeString(type, 0, type.length()-2));
      }
    }

    std::vector<WordDAG::W> &dag = seg->dag[slot].dag;
    std::vector<WordDAG::W> &cdag = seg->cdag[slot].dag;

    if(in_annot && (mode == 'O' || mode == 'B')) {
      seg->aend[slot].push_back(wid);
      in_annot = false;
    }
    if(mode == 'B' || (mode == 'I' && !in_annot)) {
      in_annot = true;
      seg->annot_type[slot].push_back(tid);
      seg->astart[slot].push_back(wid);
      cdag.resize(cid+1);
      cdag[cid].w = tid;
      cdag[cid].prev = cid-1;
      cid++;
    }

    dag.resize(wid+1);
    dag[wid].w = voc->get(word);
    dag[wid].prev = wid-1;
    wid++;

  }
  if(in_annot)
    seg->aend[slot].push_back(wid);
  delete fr;
}

struct CCosts : public WordDAGAlign::Costs {
  CCosts();
  virtual ~CCosts();
  virtual void subst(int rpos, int rw, int hpos, int hw, int &move, int &cost1, int &cost2) const;
  virtual void ins(int rpos, int rw, int hpos, int hw, int &move, int &cost1, int &cost2) const;
  virtual void del(int rpos, int rw, int hpos, int hw, int &move, int &cost1, int &cost2) const;
};

CCosts::CCosts()
{
}

CCosts::~CCosts()
{
}

void CCosts::subst(int rpos, const int rw, int hpos, int hw, int &move, int &cost1, int &cost2) const
{
  if(rw == hw) {
    cost1 = 0;
    move = C;
  } else {
    cost1 = 1;
    move = S;
  }
  cost2 = 0;
}

void CCosts::ins(int rpos, const int rw, int hpos, int hw, int &move, int &cost1, int &cost2) const
{
  move = I;
  cost1 = 1;
  cost2 = 0;
}

void CCosts::del(int rpos, int rw, int hpos, int hw, int &move, int &cost1, int &cost2) const
{
  move = D;
  cost1 = 1;
  cost2 = 0;
}

static void do_slu_alignments(int &err, int &refw)
{
  WordDAGAlign wda;
  CCosts costs;
  err = 0;
  refw = 0;

  for(auto i = segs.begin(); i != segs.end(); i++) {
    int score1, score2;
    wda.align(i->cdag[REF], i->cdag[HYP], i->alg, costs, score1, score2);
    for(unsigned int j=0; j != i->alg.size(); j++) {
      switch(i->alg[j].move) {
      case C: refw++; break;
      case I: err++; break;
      case D: err++; refw++; break;
      case S: err++; refw++; break;
      }
    }
  }
}

int main(int argc, char **argv)
{
  const char *progname = argv[0];

  if(argc != 3) {
    fprintf(stderr, "Usage:\n%s ref hyp\n\n", progname);
    exit(0);
  }

  Vocabulary *voc = new Vocabulary;
  Vocabulary *cvoc = new Vocabulary;

  load_segs(argv[1], REF, voc, cvoc);
  load_segs(argv[2], HYP, voc, cvoc);

  int sluerr, slurefw;
  do_slu_alignments(sluerr, slurefw);

  printf("%10.6f\n", sluerr*100.0/slurefw);

  return 0;
}