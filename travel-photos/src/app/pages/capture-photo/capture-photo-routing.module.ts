import { NgModule } from '@angular/core';
import { Routes, RouterModule } from '@angular/router';

import { CapturePhotoPage } from './capture-photo.page';

const routes: Routes = [
  {
    path: '',
    component: CapturePhotoPage
  }
];

@NgModule({
  imports: [RouterModule.forChild(routes)],
  exports: [RouterModule],
})
export class CapturePhotoPageRoutingModule {}
