#ifdef HLCM
#include <stdio.h>
#include <stdint.h>
#else
#include <ddp23_libs.h>
#endif

//-------------------------------------------------------------------------


#define RB    2 
#define NCHAN 2

typedef struct {
    float raw_data[RB][NCHAN]; 
    int32_t head;
} SampleBuffer;


static SampleBuffer samples[2] ;

//-------------------------------------------------------------------------


#ifdef HLCM

void load_hex_file(FILE *f, int struct_num_bytes, char *struct_ptr) {
    int count = 0;
    char token[64];
    while (count < struct_num_bytes && fscanf(f, " %63s", token) == 1) {
        if (token[0] == '#') { // in hex text file, any thing after # till end of line is comment 
            int c;
            while ((c = fgetc(f)) != '\n' && c != EOF);
            continue;
        }
        sscanf(token, "%hhx", (uint8_t *)&struct_ptr[count++]);
    }
}

#endif

//-------------------------------------------------------------------------

int main() {
    
   printf("\n\nHELLO HEX READ EXAMPLE\n\n");        
 
   // Open the hex input text file
   #ifdef HLCM
   FILE *hex_file_ptr = fopen("samples_hex.txt", "r");   
   #else 
   unsigned int samples_file_idx = bm_fopen_r("sample_file.txt") ; 
   #endif
    
   //  load the samples
   
    for (int s = 0; s < 2; s++) {
      int smp_size_buf = sizeof(SampleBuffer);
      #ifdef HLCM       
      load_hex_file(hex_file_ptr, smp_size_buf, (char *)&(samples[s]));  
      #else     
      bm_load_hex_file (samples_file_idx, smp_size_buf, (unsigned char *)  &(samples[s]));
      printf("Loaded %d bytes\n", smp_size_buf) ;    
      #endif
    }
     
   // Print Loaded samples 
   
   for (int s = 0; s < 2; s++) {
        printf("samples[%d]:\n", s);
        for (int r = 0; r < RB; r++)
            for (int c = 0; c < NCHAN; c++) {
                uint8_t *b = (uint8_t *)&samples[s].raw_data[r][c];
                printf("  raw_data[%d][%d] = %02X %02X %02X %02X\n",
                       r, c, b[0], b[1], b[2], b[3]);
            }
            printf("  head = 0x%08X\n\n", samples[s].head);
    }

   #ifdef HLCM
   fclose(hex_file_ptr); 
   #else
   bm_fclose(samples_file_idx);   
   sim_finish();  
   return 0;
   #endif
   

}
